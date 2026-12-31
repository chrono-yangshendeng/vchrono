"""CPU regression tests for isolation and search. No CUDA, weights or timings."""

import tempfile
import unittest
from pathlib import Path

import torch

from check_env import save
from packing import Layout
from run import job, pending


def reference(_, q, k, v, *args, **kw):
    return torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    ).transpose(1, 2)


def cached_reference(module, q, kv, vv, kn, vn, sink):
    return reference(module, q, torch.cat((kv, kn), 1), torch.cat((vv, vn), 1))


class TestIsolation(unittest.TestCase):
    def test_request_boundaries(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        for b in (1, 2, 4, 8):
            shape = Layout([(10, 2, i + 1) for i in range(b)], "cpu")
            x = torch.randn(1, shape.valid + shape.pad, 3, 4)
            x[:, shape.valid :] = float("nan")
            by_request = x[0].index_select(0, shape.perm)
            out = shape.sparse(None, x, x, x, None, reference)
            self.assertTrue(out.isfinite().all())
            self.assertFalse(out[:, shape.valid :].any())
            self.assertTrue(torch.equal(shape.perm.sort().values, torch.arange(shape.valid)))
            nv, v = x[:, shape.video : shape.valid], x[:, : shape.video]
            replay = shape.cached(None, nv, v, v, nv, nv, None, cached_reference)
            for i, row in enumerate(shape.rows):
                lo, hi = shape.offsets[i : i + 2]
                seq = by_request[None, lo:hi]
                expected = reference(None, seq, seq, seq)
                torch.testing.assert_close(out[:, row], expected)
                torch.testing.assert_close(replay[:, shape.nv[i]], expected[:, shape.sizes[i][0] :])
            if b > 1:
                x[:, shape.rows[-1]] = 500
                changed = shape.sparse(None, x, x, x, None, reference)
                self.assertTrue(torch.equal(changed[:, shape.rows[0]], out[:, shape.rows[0]]))
                self.assertFalse(torch.equal(changed[:, shape.rows[-1]], out[:, shape.rows[-1]]))
                updated = shape.cached(None, nv, v, v, nv, nv, None, cached_reference)
                self.assertTrue(torch.equal(updated[:, shape.nv[0]], replay[:, shape.nv[0]]))
                self.assertFalse(torch.equal(updated[:, shape.nv[-1]], replay[:, shape.nv[-1]]))

    def test_adjacent_oom(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = [job("mixed", (720, 10), b, repeat=r) for b in (1, 2, 4, 8) for r in (0, 1)]
            for item in cases[:4]:
                save(root / item["dir"] / "complete.json", {})
                save(root / item["dir"] / "meter.json", {})
            save(root / cases[4]["dir"] / "failed.json", {"oom": True, "job": cases[4]})
            self.assertEqual([j["b"] for j in pending(root, cases)], [3, 3])


if __name__ == "__main__":
    unittest.main()
