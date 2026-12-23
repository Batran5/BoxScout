"""08_report.html: the coach's page for one clip, from 06_events.json and 07_stats.json.

One self-contained file (no network) next to 08_report.mp4, a copy of the events overlay that browsers can play.
The page makes no judgement of its own: every verdict is the Flag gate's status from src/stats.py in plain words,
and every number comes with its count and the boxer's Usual rate. Each Punch can be clicked to watch it, so a coach
can check any number by eye.
"""

import hashlib
import json
import re
import shutil
import subprocess
from html import escape
from pathlib import Path

from src.features import HANDS
from src.guards import GUARDS, dropping_hand
from src.stats import BLOCKED, BY_STYLE, FLAGGED, NO_EVIDENCE, NO_VISIBILITY, NOT_ABOVE_USUAL, NOT_FLAGGED

LEAD_IN_S = 1.5  # a clicked Punch starts playing this long before it
HABITS = {"return_drop": ("Return drop", "stays low after its own Punch"),
          "opposite_drop": ("Opposite drop", "goes low while the other hand punches")}
PROTOCOL = {"fps<50": "it was filmed at fewer than 50 frames per second, so fast hands blur or are skipped"}


def web_video(src: Path, dst: Path) -> bool:
    """Copy src to an .mp4 browsers can play (OpenCV writes one they can't). False without ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe is None:
        return False
    tmp = dst.with_suffix(".tmp.mp4")
    run = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf", "scale='min(1280,iw)':-2",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "27", "-g", "30", "-pix_fmt", "yuv420p",
                          "-movflags", "+faststart", str(tmp)], capture_output=True, text=True)
    if run.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"ffmpeg could not convert {src}: {run.stderr.strip()[-300:]}")
    tmp.replace(dst)
    return True


def write_report(events: dict, stats: dict, meta: dict, name: str, overlay: Path, html: Path, video: Path) -> bool:
    """Write the page, and the video when it is missing or the events changed. Returns whether there is a video."""
    key = hashlib.sha1(json.dumps(events["cache_key"], sort_keys=True).encode()).hexdigest()
    old = re.search(r"<!-- video (\w+) -->", html.read_text(encoding="utf-8")) if html.is_file() else None
    ok = (video.is_file() and old is not None and old[1] == key) or web_video(overlay, video)
    tmp = html.with_suffix(".tmp")
    tmp.write_text(render(events, stats, meta, name, video.name if ok else None, key if ok else "none"), encoding="utf-8")
    tmp.replace(html)
    return ok


def clock(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}" if t % 60 < 59.95 else f"{int(t // 60) + 1}:00.0"


def minutes(t: float) -> str:
    return f"{round(t) // 60}:{round(t) % 60:02d}"


def hand_name(hand: str, role: str | None) -> str:
    return f"{role.capitalize()} hand ({hand})" if role else f"{hand.capitalize()} hand"


def _roles(stance: str | None) -> dict[str, str | None]:
    lead = {"orthodox": "left", "southpaw": "right"}.get(stance or "")
    return {h: None if lead is None else ("lead" if h == lead else "rear") for h in HANDS}


def verdict(habit: str, entry: dict, gates: dict) -> tuple[str, str, str]:
    """(kind, short label, sentence) for one Habit: the Flag gate's status in plain words."""
    s, n, need = entry["status"], entry["pooled"]["n"], gates["flag_min_n"]
    if s == FLAGGED:
        return "flag", "Flag", "Happens on most Punches, and clearly more often than usual."
    if s == BLOCKED:
        return "warn", "Not confirmed", "The numbers are strong enough for a Flag, but the footage breaks the filming rules."
    if s == NO_VISIBILITY:
        who = "This hand was" if habit == "return_drop" else "The hand that was harder to see was"
        seen = "an unknown share" if entry["coverage"] is None else f"{entry['coverage']:.0%}"
        return "unknown", "Can't tell", (f"{who} in view for {seen} of the clip. "
                                         f"At least {gates['flag_min_coverage']:.0%} is needed.")
    if s == NO_EVIDENCE:
        n = min(n, entry["usual"]["n"]) if n >= need else n
        return "unknown", "Too few Punches", f"{n} could be checked. At least {need} are needed."
    if s == NOT_ABOVE_USUAL:
        return "none", "No clear difference", "Not clearly more often than when this boxer isn't punching."
    if s == NOT_FLAGGED:
        return "none", "No Flag", "Not shown to happen on most Punches."
    raise ValueError(f"unknown Flag status {s!r}")


def _pct(x: float | None) -> str:
    return "unknown" if x is None else f"{x:.0%}"


def _habit_row(habit: str, hand: str, entry: dict, roles: dict, gates: dict, guard: str | None) -> str:
    title, what = HABITS[habit]
    acting = dropping_hand(habit, hand)
    if entry["status"] == BY_STYLE:
        return (f'<article class="habit none"><div><h3>{hand_name(acting, roles[acting])} {what}</h3>'
                f'<p class="term">{title}</p></div><div><p>Not counted as a drop.</p></div><div><p class="verdict">'
                f'<span aria-hidden="true"></span>Low by style</p><p>This hand is meant to be low in the '
                f'{GUARDS[guard].label} style.</p></div></article>')
    p, usual = entry["pooled"], entry["usual"]["rate"]
    kind, label, why = verdict(habit, entry, gates)
    if p["rate"] is None:
        chart, numbers = "", "No Punch could be checked."
    else:
        lo, hi = p["ci95"]
        tick = "" if usual is None else f'<i class="usual" style="left:{usual:.1%}"></i>'
        chart = (f'<div class="track" aria-hidden="true"><i class="ci" style="left:{lo:.1%};width:{hi - lo:.1%}"></i>'
                 f'{tick}<i class="dot" style="left:{p["rate"]:.1%}"></i></div>')
        numbers = (f"<b>{p['yes']} of {p['n']}</b> Punches ({_pct(p['rate'])}, likely range {lo:.0%} to {hi:.0%}). "
                   f"Usually: {_pct(usual)}.")
        if p["unknown"]:
            numbers += f" {p['unknown']} more couldn't be checked."
    button = (f'<button type="button" class="show" data-habit="{habit}" data-hand="{hand}">Show these {p["yes"]}</button>'
              if p["yes"] else "")
    return (f'<article class="habit {kind}"><div><h3>{hand_name(acting, roles[acting])} {what}</h3>'
            f'<p class="term">{title}</p></div><div>{chart}<p>{numbers}</p></div>'
            f'<div><p class="verdict"><span aria-hidden="true"></span>{label}</p><p>{why}</p>{button}</div></article>')


def _yes(v: bool | None, by_style: bool) -> str:
    if by_style:
        return "low by style"
    return "not visible" if v is None else ("yes" if v else "no")


def _timeline(rounds: list[dict], punches: list[dict], roles: dict) -> str:
    out = []
    for r in rounds:
        length = max(r["end_s"] - r["start_s"], 1e-6)
        lanes = []
        for hand in sorted(HANDS, key=lambda h: roles[h] == "rear"):
            dots = "".join(
                f'<button type="button" class="p" data-i="{i}" style="left:{(p["peak_s"] - r["start_s"]) / length:.2%}" '
                f'aria-label="{hand} hand Punch at {clock(p["peak_s"])}"></button>'
                for i, p in enumerate(punches) if p["hand"] == hand and p["round"] == r["round"])
            lanes.append(f'<div class="lane"><span>{hand_name(hand, roles[hand])}</span><div>{dots}</div></div>')
        out.append(f'<div class="round"><h3>Round {r["round"]} <small>{minutes(r["start_s"])} to {minutes(r["end_s"])}</small>'
                   f'</h3>{"".join(lanes)}</div>')
    return "".join(out)


def _rounds_table(stats: dict, roles: dict) -> str:
    box = stats["boxers"]["subject"]
    hands = sorted(HANDS, key=lambda h: roles[h] == "rear")
    head = "".join(f'<th scope="col">{hand_name(h, roles[h])}</th>' for h in hands)
    rows = ""
    for i, d in enumerate(stats["distance"]["rounds"]):
        cells = "".join(f"<td>{box['punches'][h]['rounds'][i]['n']}</td>" for h in hands)
        dist = "unknown" if not d["frames"] else f"{d['median']:.1f} ({d['p25']:.1f} to {d['p75']:.1f})"
        rows += f'<tr><th scope="row">{d["round"]}</th>{cells}<td>{dist}</td></tr>'
    return (f'<div class="scroll"><table><thead><tr><th scope="col">Round</th>{head}'
            f'<th scope="col">Distance, in torso lengths</th></tr></thead><tbody>{rows}</tbody></table></div>')


def _punch_table(punches: list[dict], roles: dict, low: list[str]) -> str:
    rows = "".join(
        f'<tr data-i="{i}"><td><button type="button" class="t" data-i="{i}">{clock(p["peak_s"])}</button></td>'
        f'<td>{"none" if p["round"] is None else p["round"]}</td><td>{hand_name(p["hand"], roles[p["hand"]])}</td>'
        f'{"".join(f"<td>{_yes(p[h], dropping_hand(h, p['hand']) in low)}</td>" for h in HABITS)}</tr>' for i, p in enumerate(punches))
    return ('<div class="scroll"><table id="list"><thead><tr><th scope="col">Time</th><th scope="col">Round</th>'
            '<th scope="col">Punch by</th><th scope="col">Return drop</th><th scope="col">Opposite drop</th></tr></thead>'
            f"<tbody>{rows}</tbody></table></div>")


def _headline(stats: dict) -> str:
    flags = stats["flags"]
    if not flags:
        return "No Flags in this clip"
    return "1 Flag in this clip" if len(flags) == 1 else f"{len(flags)} Flags in this clip"


def render(events: dict, stats: dict, meta: dict, name: str, video: str | None, video_key: str = "none") -> str:
    """The whole page as a string. `video` is the file name of the playable copy, next to the page."""
    punches = events["boxers"]["subject"]["punches"]
    stance = (stats.get("stances") or {}).get("subject")
    roles = _roles(stance)
    box = stats["boxers"]["subject"]
    habits, low = box["habits"], box.get("low_by_style", [])
    guard = (stats.get("guards") or {}).get("subject")
    rows = "".join(_habit_row(h, hand, habits[h][hand], roles, stats["gates"], guard)
                   for h in HABITS for hand in sorted(HANDS, key=lambda x: roles[dropping_hand(h, x)] == "rear"))
    notes = ["BoxScout misses some Punches and marks some that weren't thrown. Counts are what it found, not a full "
             "count, so watch the Punches behind a number before acting on it."]
    broken = [PROTOCOL.get(w, w) for w in stats["protocol_warnings"]]
    if broken:
        notes.append(f"This clip can't produce Flags because {'; '.join(broken)}.")
    if any(w.startswith("trained_on_this_clip") for w in events.get("warnings", [])):
        notes.append("The Punch model was trained on this clip, so its Punches look more accurate here than on new footage.")
    if stance is None:
        notes.append("No Stance was given, so hands are shown as left and right only.")
    for h in box.get("ask_style", []):
        notes.append(f"{hand_name(h, roles[h])} is low {box['guard_down_share'][h]:.0%} of the time. If that is this boxer's "
                     "style, run the clip again with --guard, so it isn't counted as dropping.")
    if video:
        player = (f'<video id="v" controls preload="metadata" src="{escape(video, quote=True)}"></video>'
                  '<p class="hint" id="now" aria-live="polite">Pick a Punch to watch it.</p>')
    else:
        player = ('<p class="note">There is no video on this page because ffmpeg isn\'t installed. '
                  "Open 06_events.mp4 in a video player and use the times below.</p>")
    data = json.dumps([{"t": p["peak_s"], "hand": p["hand"], "who": hand_name(p["hand"], roles[p["hand"]]),
                        "return_drop": p["return_drop"], "opposite_drop": p["opposite_drop"]} for p in punches])
    facts = [minutes(meta["video"]["duration_s"]) + " long", f"{len(meta['rounds'])} round{'s' * (len(meta['rounds']) != 1)}",
             f"{len(punches)} Punches found"] + ([stance.capitalize()] if stance else []) \
        + ([GUARDS[guard].label] if guard else [])
    return TEMPLATE.format(
        key=video_key, name=escape(name), css=CSS, js=JS.replace("LEAD_IN", str(LEAD_IN_S)), facts=" · ".join(facts),
        headline=_headline(stats), notes="".join(f"<p>{escape(n)}</p>" for n in notes), habits=rows, player=player,
        timeline=_timeline(meta["rounds"], punches, roles), rounds=_rounds_table(stats, roles),
        punches=_punch_table(punches, roles, low), data=data.replace("<", "\\u003c"))


TEMPLATE = """<!DOCTYPE html>
<!-- video {key} -->
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BoxScout: {name}</title><style>{css}</style></head><body><main>
<header><p class="eyebrow">BoxScout report on the Subject</p><h1>{name}</h1><p class="facts">{facts}</p></header>
<section class="top"><h2>{headline}</h2>{notes}</section>
<section><h2>Habits</h2>
<p class="legend"><span><i class="dot"></i>On Punches</span><span><i class="ci"></i>Likely range (95%)</span>
<span><i class="usual"></i>Usually, when not punching</span><span class="scale">Scale: 0% to 100%</span></p>
{habits}</section>
<section id="watch"><h2>Watch the Punches</h2>{player}
<p class="filter"><span id="which">Showing all Punches</span><button type="button" id="all" hidden>Show all</button></p>
{timeline}</section>
<section><h2>Round by round</h2>{rounds}
<p class="hint">Distance is between the boxers' hips: the middle value, then the range it stayed in half of the time.</p></section>
<section><details><summary>Every Punch found</summary>{punches}</details></section>
</main><script>const P={data};{js}</script></body></html>
"""

CSS = """
:root{color-scheme:light;--page:#f6f6f4;--card:#fff;--ink:#191919;--soft:#595959;--line:#dededa;--mark:#257de0;--quiet:#8b8b86;--warn:#fbb315;--crit:#dc3c3d}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--page:#101010;--card:#191919;--ink:#efefef;--soft:#adadad;--line:#383838;--mark:#338ced;--quiet:#85857f}}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,"Segoe UI",sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 64px}h1{font-size:30px;line-height:1.2;margin:0;overflow-wrap:anywhere}
h2{font-size:20px;margin:0 0 12px}h3{font-size:16px;margin:0}p{margin:0}section{margin-top:36px}
.eyebrow,.facts,.hint,.term,.legend,small{color:var(--soft);font-size:14px;font-weight:400}.facts{margin-top:4px}
.top{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px}.top p+p{margin-top:8px}.top p,.note{max-width:75ch}
.legend{display:flex;flex-wrap:wrap;gap:6px 22px;margin-bottom:8px}.legend span{display:inline-flex;align-items:center;gap:8px}
.habit{display:grid;grid-template-columns:1fr 1.25fr 1fr;gap:24px;padding:18px 0;border-top:1px solid var(--line)}.habit p{font-size:15px}
.habit .term{font-size:14px}.track{position:relative;height:24px;margin-bottom:6px}.track:before{content:"";position:absolute;inset:11px 0 auto;height:1px;background:var(--line)}
.track i{position:absolute}.ci{height:4px;border-radius:2px;background:var(--mark);opacity:.4;top:10px}.dot{width:12px;height:12px;border-radius:50%;background:var(--mark);top:6px;margin-left:-6px;box-shadow:0 0 0 2px var(--page)}
.usual{width:2px;height:20px;background:var(--ink);top:2px;margin-left:-1px}.legend i{display:inline-block;margin:0}.legend .ci{width:24px}.legend .usual{height:16px}
.verdict{font-weight:600}.verdict span{display:inline-block;width:18px}.unknown .verdict span:before{content:"?"}.none .verdict span:before{content:"\\2013"}
.flag .verdict span:before{content:"\\2691";color:var(--crit)}.warn .verdict span:before{content:"\\26A0"}
button{font:inherit;color:inherit;cursor:pointer}.show,#all{margin-top:8px;padding:5px 12px;font-size:14px;background:var(--card);border:1px solid var(--quiet);border-radius:6px}
.show:hover,#all:hover{border-color:var(--ink)}:focus-visible{outline:2px solid var(--mark);outline-offset:2px}
video{display:block;width:100%;max-height:72vh;background:#000;border-radius:8px}.hint{margin-top:8px}.filter{display:flex;gap:14px;align-items:center;margin:18px 0 4px;min-height:36px}#all{margin:0}
.round{margin-top:14px}.lane{display:grid;grid-template-columns:140px 1fr;align-items:center;font-size:14px;color:var(--soft)}
.lane>div{position:relative;height:28px;border-bottom:1px solid var(--line);margin:0 8px}.p{position:absolute;top:2px;width:16px;height:24px;margin-left:-8px;padding:0;border:0;background:none}
.p:before{content:"";position:absolute;left:3px;top:7px;width:10px;height:10px;border-radius:50%;background:var(--mark);box-shadow:0 0 0 1.5px var(--page)}
.p.off{pointer-events:none}.p.off:before{background:var(--line)}.p:not(.off){z-index:1}.p.on{z-index:2}.p:hover,.p:focus-visible{z-index:3}.p:hover:before{transform:scale(1.3)}.p.on:before{background:var(--ink);transform:scale(1.4)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:7px 14px 7px 0;border-bottom:1px solid var(--line)}
th{font-weight:600}.t{background:none;border:0;padding:0;text-decoration:underline;text-underline-offset:3px}summary{cursor:pointer;font-size:20px;font-weight:600;margin-bottom:12px}[hidden]{display:none!important}
@media (max-width:760px){.habit{grid-template-columns:1fr;gap:10px}.lane{grid-template-columns:1fr}.lane>div{margin:0 8px 8px}}
@media print{video,.show,.filter{display:none}body{background:#fff}}
"""

JS = """
const v=document.getElementById('v'),now=document.getElementById('now'),all=document.getElementById('all'),which=document.getElementById('which');
const dots=[...document.querySelectorAll('.p')],rows=[...document.querySelectorAll('#list tbody tr')];
const time=t=>Math.floor(t/60)+':'+String(Math.floor(t%60)).padStart(2,'0');
if(v)v.addEventListener('error',()=>now.textContent="The video couldn't be loaded. Keep 08_report.mp4 in the same folder as this page.");
dots.forEach(d=>{const p=P[d.dataset.i],low=[p.return_drop&&'Return drop',p.opposite_drop&&'Opposite drop'].filter(Boolean).join(', ');d.title=time(p.t)+', '+p.who+(low?': '+low:'')});
function watch(i){const p=P[i];dots.forEach(d=>d.classList.toggle('on',d.dataset.i==i));if(!v||v.error)return;
 v.currentTime=Math.max(0,p.t-LEAD_IN);v.play().catch(()=>{});now.textContent='Playing: '+p.who+' at '+time(p.t);v.scrollIntoView({block:'nearest'})}
function filter(habit,hand,label){const ok=i=>!habit||(P[i].hand===hand&&P[i][habit]===true);
 dots.forEach(d=>{const y=ok(d.dataset.i);d.classList.toggle('off',!y);d.tabIndex=y?0:-1});rows.forEach(r=>r.hidden=!ok(r.dataset.i));
 which.textContent=label||'Showing all Punches';all.hidden=!habit}
document.querySelectorAll('.p,.t').forEach(b=>b.addEventListener('click',()=>watch(b.dataset.i)));
document.querySelectorAll('.show').forEach(b=>b.addEventListener('click',()=>{filter(b.dataset.habit,b.dataset.hand,'Showing: '+b.closest('.habit').querySelector('h3').textContent);document.getElementById('watch').scrollIntoView()}));
all.addEventListener('click',()=>filter());
"""
