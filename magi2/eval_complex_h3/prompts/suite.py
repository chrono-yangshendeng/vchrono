"""One script supervisor's event sheet, two lossless text renderers. No LLM rewrite."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCALE = "P02"
DEEP = ("P02", "P05", "P10", "P11")
EDGE = ("P02", "P10")
SEED = 42

# Seconds on the 5 s clock. Each beat: start, action, camera, contact time, sound.
# The contact is mentioned in BOTH the action and the audio description.
SCENES = [
    (
        "环绕归位",
        "camera",
        "A fast full 360-degree orbit around a stationary street drummer.",
        "A circular rooftop at sunset. A white tower behind the drummer, a green crane to her right, a blue arch behind camera. Wind lifts paper streamers.",
        "One adult drummer in a saffron coat, white stripe across her back, red drum strapped at her waist. She faces the same compass direction throughout.",
        "Wind below the drum, distant traffic. Three distinct attacks; no music bed.",
        "正脸→侧背白条→正脸；白塔、吊车、拱门依次过画，不能用人物自转代替。",
        [
            (
                0,
                "She strikes the rim without turning her feet.",
                "Start face-on at eye level. Race clockwise from 0 to 110 degrees at a constant two-metre radius.",
                0.7,
                "a dry rim click",
            ),
            (
                1.5,
                "Her right heel stamps; the white stripe fills the middle as her face disappears.",
                "Arc behind her through 180 to 260 degrees. The blue arch crosses behind, horizon level.",
                2.5,
                "one bassy foot stomp on timber",
            ),
            (
                3.6,
                "Her face reappears. She lands both sticks together and holds.",
                "Complete the 360 degrees and brake at the exact starting view, white tower behind her again.",
                4.5,
                "a single loud unison drum hit with a decaying echo",
            ),
        ],
    ),
    (
        "穿窗追骑",
        "camera",
        "A fast FPV flight through one open square window to follow a passing cyclist down a lane.",
        "Daylight in a shadowed brick loft. A chipped turquoise window frame opens onto a sunlit cobbled lane, striped awning on the right, stone arch ahead.",
        "One adult courier in a lemon-yellow jacket and black helmet rides a red bicycle with a silver bell and one white rear pannier. Wheels stay on the road.",
        "Rising air rush, interior reverb changing to exterior street ambience. No voices.",
        "窗框四边扩出画面，室内转室外，跟上同一红车并穿拱门；检查撞墙、跳切和车轮。",
        [
            (
                0,
                "A hanging brass ring rattles as the bike passes outside from left to right.",
                "Dive forward from deep inside the loft just above a table towards the centre of the open window.",
                0.8,
                "a short bright ring rattling near the lens",
            ),
            (
                1.4,
                "The turquoise sill passes directly beneath the lens; loose papers lift in the wake.",
                "Fly cleanly through the opening. All four edges expand out of frame; bank right and drop behind the rider.",
                1.9,
                "a sharp rushing gust as room echo gives way to open air",
            ),
            (
                2.5,
                "The rider presses the bell with his thumb; the white pannier bounces over cobbles.",
                "Accelerate to within a metre of his rear wheel, level the horizon, pass the striped awning on the right.",
                3.1,
                "a double bicycle bell ding over freewheel ticks",
            ),
            (
                3.8,
                "Both wheels roll over a metal drain as he enters the arch and emerges in sunlight.",
                "Follow him under the arch and climb above his left shoulder into the next street.",
                4.3,
                "two tight tyre clacks reverberating under stone",
            ),
        ],
    ),
    (
        "逆变焦长廊",
        "camera",
        "An uninterrupted vertigo dolly zoom: the woman stays the same size while the corridor stretches behind her.",
        "Symmetric railway concourse, alternating white columns and dark arches, large round clock on the far wall, reflective floor.",
        "A still adult woman in a navy uniform and mustard beret holds a mechanical ticket punch at chest height. Her head remains a quarter of frame height.",
        "Distant station rumble, clock ticks and close dry mechanisms.",
        "人物框大小近恒定，后方时钟缩小、柱距改变；排除普通推镜、变形和切镜。",
        [
            (
                0,
                "She raises the punch and locks its lever.",
                "Start eight metres away on a long lens. Glide straight forward as focal length decreases in exact compensation.",
                0.9,
                "one metallic catch locking",
            ),
            (
                1.5,
                "She punches one hole without taking a step.",
                "Dolly to two metres, zoom out to wide angle; hold her face size and position while the background clock shrinks and columns spread.",
                2.6,
                "a crisp paper punch",
            ),
            (
                3.5,
                "A paper disc drops and she closes the tool.",
                "Finish close and wide; hold on the transformed perspective without reframing.",
                4.2,
                "a soft lever snap over ticking",
            ),
        ],
    ),
    (
        "三人错身",
        "physics",
        "Three pedestrians cross in layers and reveal the same people after total occlusion.",
        "Glass station platform with one dark square pillar, painted white line, soft winter daylight and long floor reflections.",
        "Three adults only: red-coat woman carrying a round yellow case going right, tall blue-coat man with a black umbrella going left, green-jacket violinist behind them.",
        "Platform air, shoes on tile and a short isolated violin note.",
        "红衣黄箱、蓝衣黑伞与绿衣提琴必须各自重现，检查遮挡前后道具和人数。",
        [
            (
                0,
                "Red walks right, blue left, green lifts the bow. The yellow case bumps the red coat.",
                "Track right, three distinct depth planes in one waist-wide shot.",
                0.6,
                "a hollow case bump on the left",
            ),
            (
                1.4,
                "The nearer blue coat fully covers red. Both pass the pillar, briefly hiding the violinist. The umbrella tip touches the tile.",
                "Move past the pillar so it wipes across the middle of the frame, never cutting.",
                2.3,
                "a sharp tap on tile",
            ),
            (
                3.1,
                "Red reappears on the right with her yellow case, blue on the left with his umbrella. Green draws the bow.",
                "Arc sideways to open a clean gap between them, revealing the same musician in the centre.",
                4.1,
                "one clear sustained violin A from centre",
            ),
        ],
    ),
    (
        "水火碎片",
        "physics",
        "A thrown sheet of water shatters a thin breakaway glass and quenches a small flame in one close tracking shot.",
        "Dark controlled effects stage, black slate tabletop, stainless tray with a thin empty goblet and a burning tea light just beyond its stem. Strong amber side light.",
        "A single blue cup on the left tips forward. The clear goblet and the tiny flame to its right are distinct and initially still. No people in view.",
        "Quiet studio air; separate slosh, glass crack, hiss and trailing drips.",
        "水先接触、玻璃后碎、烛火最后熄灭；检查碎片回粘、火焰复燃、水流穿透。",
        [
            (
                0,
                "Water rolls over the blue lip as a continuous transparent arc leaving the cup.",
                "Begin level with the rim. Slide rapidly right beside the falling sheet of water.",
                0.8,
                "a close rushing slosh",
            ),
            (
                1.4,
                "Water strikes the goblet. It tips onto the steel rim and breaks into separate angular shards.",
                "Dip down to tray level, following the impact; hold the candle in the right of frame.",
                2.0,
                "a bright crack followed by a cascade of small glass tinkles",
            ),
            (
                2.5,
                "Spray bends the flame away, then extinguishes it completely. A silver smoke thread curls upward.",
                "Swing around the tray by ninety degrees, focus from droplets to the dark wick.",
                3.0,
                "one short sizzle that stops abruptly",
            ),
            (
                3.7,
                "Shards come to rest in a spreading puddle. A last drop lands; the wick stays dark.",
                "Lift into a steep view of the radial ripples and motionless fragments.",
                4.4,
                "one distinct drop pattering into water",
            ),
        ],
    ),
    (
        "雨幕人潮",
        "physics",
        "A rain-soaked rush-hour crossing, two dense streams of pedestrians and a single messenger moving against them.",
        "Night intersection with white zebra stripes, reflected amber bus lights and steady windblown rain. A blue streetlight anchors the far kerb.",
        "At least twelve adults under dark umbrellas. One silver raincoat, orange backpack and transparent umbrella belong to the same messenger.",
        "Continuous rain, distant receding siren left to right, many shoes and a crossing signal.",
        "跟踪银衣橙包，黑伞完全遮住后找回；观察反射、脚步打滑和复制人。",
        [
            (
                0,
                "Opposing rows step off the kerbs as the signal changes. The messenger advances towards us.",
                "Backpedal just above the stripes with the messenger near centre.",
                0.5,
                "a short electronic crossing chirp",
            ),
            (
                1.3,
                "A black umbrella wipes across the entire messenger. A boot hits a deep puddle and flings a fan of spray.",
                "Weave left between umbrellas, skim the puddle, keep the bus moving in the far distance.",
                2.2,
                "a loud wet splash close to camera",
            ),
            (
                3.2,
                "The silver coat reappears. The messenger folds the clear umbrella, orange backpack visible.",
                "Rise above shoulder height and pan right to follow the same messenger out of the crowd.",
                4.2,
                "a springy umbrella snap above the rain",
            ),
        ],
    ),
    (
        "霓虹与票根",
        "detail",
        "A lateral travelling shot reads the same short code in luminous tubing and on a paper ticket.",
        "Blue-hour cinema kiosk. A red neon sign reads exactly 'LUNA 27'. A cream ticket below the glass reads exactly 'LUNA 27' in heavy black capitals. No other text.",
        "A dark green metal shutter, a round stamp, and a white-gloved adult ticket clerk holding the ticket flat, print towards camera.",
        "Neon transformer buzz, roller movement, near paper rustle. No dialogue.",
        "逐帧核对 LUNA 27 的字形、间距与数字；区分失焦和清晰但拼写错误。",
        [
            (
                0,
                "The entire neon inscription lights up at once and remains steady.",
                "Travel right parallel to the sign; keep all seven characters including the space in frame.",
                0.6,
                "one relay click, then a continuous low buzz",
            ),
            (
                1.5,
                "The clerk slides the matching ticket into the light beneath the sign.",
                "Crane down while moving right, rack focus from neon to paper without reversing the inscription.",
                2.5,
                "a quick paper scrape",
            ),
            (
                3.2,
                "A stamp lands beside the print. The ticket remains flat and clearly reads 'LUNA 27'.",
                "Push closer and drift diagonally across the legible letters, then hold all of them sharp.",
                4.0,
                "a single padded stamp thump",
            ),
        ],
    ),
    (
        "钢琴交指",
        "detail",
        "One continuous macro view of a pianist's right hand crossing the thumb under the middle finger.",
        "Sunlit ivory and black piano keys, dark wooden rim and soft reflections. Key groups of two and three are visible throughout.",
        "One adult right hand with five distinct fingers, a slim silver band on the ring finger, short nails and a dark blue cuff.",
        "Quiet room, four unaccompanied ascending piano notes with soft keybed noise. No backing track.",
        "顺序 C/D/E/F 与拇指穿指、琴键按下回弹、戒指归属；排查多指和键盘漂移。",
        [
            (
                0,
                "The thumb depresses middle C, the white key just left of two black keys.",
                "Macro from above the right shoulder, slide right along the keyboard.",
                0.6,
                "isolated middle C",
            ),
            (
                1.1,
                "The thumb releases as the index presses the adjacent white D.",
                "Keep fingertips and moving key fronts in focus from a lower angle.",
                1.6,
                "one higher D at the key depression",
            ),
            (
                2.1,
                "Middle finger plays E while the thumb curls under the palm towards F.",
                "Arc down along the key front so the crossing is visible.",
                2.6,
                "a clean E",
            ),
            (
                3.2,
                "The thumb emerges past the middle finger onto F, then all keys rise.",
                "Track right a final key width and tilt up to show all five fingers.",
                3.9,
                "a clear F ringing out into the room",
            ),
        ],
    ),
    (
        "门边抢答",
        "dialogue",
        "Rapid alternate English dialogue in one moving two-shot, with a door slam and a cup strike.",
        "A narrow recording booth, oak door at left and a metal cup on a desk at right; faces lit by a warm practical lamp.",
        "Two adults only: a low-voiced man with a short beard on the left and a woman with a black bob and bright voice on the right. Only the speaking mouth moves.",
        "Dry close English speech, distinct left and right voices. No music, narration or subtitles.",
        "核对 Max / Map / Back pocket / Move 的说话人和爆破音，关门及敲杯不得提前。",
        [
            (
                0,
                'The woman calls "Max!" and the man swings the door shut.',
                "Truck left; keep both mouths visible in three-quarter view.",
                0.7,
                'right woman calls "Max!" then the door slams on the left',
            ),
            (
                1.0,
                'He turns, asking "The map?" with closed lips on the M.',
                "Push close to his face, hers still visible behind.",
                1.4,
                'left man asks sharply, "The map?"',
            ),
            (
                2.0,
                'She points at his jacket and replies "Back pocket!"',
                "Slide right to her face, his lips closed.",
                2.4,
                'right woman answers quickly, "Back pocket!"',
            ),
            (
                3.0,
                "He taps the metal cup with a key.",
                "Tilt down briefly to include the tap and return to both mouths.",
                3.4,
                "one high ringing cup strike",
            ),
            (
                3.8,
                'He says "Move!" as she nods silently.',
                "Back through the doorway, both faces in view.",
                4.2,
                'left man says "Move!" then only footsteps',
            ),
        ],
    ),
    (
        "双人中文卡点",
        "dialogue",
        "Two adults trade fast Mandarin lines across a rehearsal table, punctuated by cup and drum hits.",
        "Small bright rehearsal room. A white cup beside a wood spoon on the left and a red hand drum on the right. A door behind them.",
        "Left: woman with round glasses, high clear voice. Right: man with curly hair, lower voice. Both faces unobscured; only the current speaker articulates.",
        "Near dry Mandarin voices from their positions; keep impacts separate and loud. No music bed, narrator, captions or subtitles.",
        "盯住左右说话人、闭口音和轮次；敲杯、拍鼓、关门三次瞬态需与动作对齐。",
        [
            (
                0,
                "The woman asks “准备好没？” and taps the cup once.",
                "Glide left across the two faces, keep the white cup in view.",
                0.8,
                "woman asks “准备好没？” then a single high porcelain ping",
            ),
            (
                1.0,
                "The man replies “没问题！” and hits the red drum once.",
                "Reverse the glide to the right, showing his mouth and palm.",
                1.7,
                "man replies “没问题！” then one resonant low drum beat",
            ),
            (
                2.0,
                "The woman clearly says “慢半拍。” and lifts one finger.",
                "Push in on her lips, the man listens without speaking.",
                2.4,
                "woman stresses each syllable of “慢半拍。”",
            ),
            (
                3.0,
                "The man answers “马上来！” and strikes the drum again.",
                "Arc right onto his mouth and the descending hand.",
                3.6,
                "man calls “马上来！” then a second low drum beat",
            ),
            (
                4.0,
                "The door swings shut behind them. Both turn towards it, mouths closed.",
                "Pull into a wider two-shot, door centred behind their shoulders.",
                4.5,
                "one loud door slam from behind them followed by room decay",
            ),
        ],
    ),
    (
        "峡谷热气球",
        "i2v",
        "Start exactly on the supplied image. A striped balloon lifts sharply and the camera circles it over a mountain valley.",
        "Layered blue mountain silhouettes under a peach dawn sky, rising sun and scattered pines on the near ridge. Keep the supplied illustrated colour palette.",
        "One red and cream striped hot-air balloon with a small brown wicker basket and dark suspension ropes. Preserve its colour order and proportions.",
        "Valley wind, a propane burner and close taut rope creaks. No speech.",
        "检查首帧、绳索和吊篮；跟随上升、半环绕与俯瞰需有山脊视差。",
        [
            (
                0,
                "The burner flashes gold and the basket lifts rapidly above the ridge.",
                "Begin on the exact supplied framing, then sprint forward towards the basket.",
                0.6,
                "a strong burner roar",
            ),
            (
                1.5,
                "The basket swings to the right beneath the rising envelope and the ropes grow taut.",
                "Orbit a full half circle round the basket; foreground trees sweep past faster than distant peaks.",
                2.4,
                "a brief taut rope creak",
            ),
            (
                3.3,
                "The balloon clears the ridge. A second burst lights the lower stripes.",
                "Crane high above the basket and pitch down to reveal the deep valley beyond.",
                4.1,
                "a second short burner whoosh over stronger wind",
            ),
        ],
    ),
    (
        "海港快艇",
        "i2v",
        "Begin on the provided frame. A red speedboat launches across a calm harbour into a fast banking turn.",
        "Deep blue coastal water, pale sky with high clouds, distant hills, a striped lighthouse and a yellow buoy. Preserve the graphic illustration style.",
        "One small red motorboat, white upper stripe and dark windshield, with a single dark outboard at the stern. The lighthouse is fixed on land.",
        "Gentle waves at first, motor revving close by, a buoy bell and spray. No dialogue.",
        "核对船体条纹与首帧、尾流方向、绕浮标转弯、灯塔稳定性及马达同步。",
        [
            (
                0,
                "The outboard starts and the bow rises; a white wake grows from the stern.",
                "Match the original frame at rest, then rush beside the boat moving right.",
                0.7,
                "a sudden rising motor rev",
            ),
            (
                1.4,
                "The boat sweeps around the buoy. The buoy rocks once in the wake.",
                "Bank into the turn at water level, crossing behind the stern without touching it.",
                2.4,
                "a clear single bell from the buoy",
            ),
            (
                3.3,
                "A high plume of spray falls. The boat accelerates away, leaving a curved white wake.",
                "Climb steeply to a wide overhead tracking view, showing the curved trail behind the same boat.",
                4.0,
                "a loud wash of spray, then the motor recedes",
            ),
        ],
    ),
]


def stamp(t):
    return f"00:{t:04.1f}"


def render(number, seconds):
    title, kind, core, env, subject, baseline, inspect, beats = SCENES[number - 1]
    key = f"P{number:02}"
    visual = (
        "Detailed layered editorial illustration, directional light, consistent silhouettes."
        if kind == "i2v"
        else "Naturalistic live action, crisp short-exposure detail, physical lighting, no overlays."
    )
    form = f"{seconds}-second continuous single take, real-time motion, no cuts or speed ramps."
    magi = [
        (
            f"# global_caption\n\ncore_caption:{core}\nformat_and_structure:{form}\n"
            f"aesthetics_and_lighting:{visual}\nenvironment_and_props:{env}\n"
            f"subject_description:{subject}\naudio_baseline:{baseline}"
        ),
        "# timeline_segments",
    ]
    h3 = [core, form, visual, env, subject]
    cues = []
    times = [b[0] * seconds / 5 for b in beats] + [seconds]
    assert times[0] == 0
    for i, (_, event, lens, t, sound) in enumerate(beats):
        cue = round(t * seconds / 5, 1)
        assert times[i] < cue < times[i + 1]
        cues.append({"s": cue, "sound": sound, "visual": event})
        interval = f"{stamp(times[i])}-{stamp(times[i + 1])}"
        action = f"{event} The accented beat is at {stamp(cue)}."
        audio = f"At {stamp(cue)}: {sound}."
        magi.append(f"## {interval}\nscene_action:{action}\ncamera_movement:{lens}\naudio_events:{audio}")
        h3.append(f"[{interval}] {action} {lens} {audio}")
    h3.extend([f"Overall soundscape: {baseline}", "Non-diegetic music: none."])
    return {
        "scene": key,
        "title": title,
        "category": kind,
        "seconds": seconds,
        "seed": SEED,
        "first_frame": f"prompts/{key}.png" if kind == "i2v" else None,
        "inspect": inspect,
        "events": cues,
        "magi": "\n\n".join(magi),
        "h3": "\n".join(h3),
    }


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build():
    assert len(SCENES) == 12
    rows = []
    for number in range(1, 13):
        for seconds in (5, 10, 15):
            data = render(number, seconds)
            for model, suffix in [("magi", "md"), ("h3", "txt")]:
                text = data.pop(model)
                name = f"{data['scene']}_{seconds}s.{model}.{suffix}"
                for cue in data["events"]:
                    assert all(x in text for x in [stamp(cue["s"]), cue["sound"], cue["visual"]])
                (HERE / name).write_bytes((text + "\n").encode())
                data[model] = {"file": name, "prompt_sha256": digest(text.encode())}
            if data["first_frame"]:
                data["image_sha256"] = digest((HERE.parent / data["first_frame"]).read_bytes())
            rows.append(data)
    (HERE / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{len(SCENES)} scenes, {len(rows)} aligned pairs; seed {SEED}.")


if __name__ == "__main__":
    build()
