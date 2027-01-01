"""Local HTML review page. It links to the original images on disk; nothing is uploaded."""
import html
import json
from pathlib import Path

import data

CHOICES = [("same_image", "ภาพเดียวกัน"), ("same_wound", "แผลเดียวกัน คนละภาพ"), ("different", "คนละแผล")]
SECTIONS = [
    ("extra", "ก. SIFT จับคู่ได้ แต่ similarity ต่ำกว่าเกณฑ์ในแผน (ต้องเลือกทุกคู่)"),
    ("sift", "ข. SIFT ยืนยันตามกฎในแผน"),
    ("cos", "ค. จัดกลุ่มเพราะ similarity > 0.93 แต่ SIFT ไม่ยืนยัน (อาจเป็นคนละแผล)"),
]
CSS = """body{font:16px/1.5 'Leelawadee UI',Tahoma,sans-serif;margin:0 auto;max-width:900px;padding:20px 20px 260px;color:#222;background:#fff}
.p{border:1px solid #ccc;border-radius:8px;padding:12px;margin:14px 0}.x{border:2px solid #b3261e}
.i{display:flex;gap:12px}.i figure{margin:0;flex:1;text-align:center}.i img{width:100%;max-width:400px;aspect-ratio:1}
label{margin-right:18px;cursor:pointer}small{color:#555}
footer{position:fixed;bottom:0;left:0;right:0;background:#f3f3f3;border-top:1px solid #bbb;padding:12px 20px}
textarea{width:100%;height:90px;box-sizing:border-box}"""
JS = """const P=%s,K='pi-review-v2',S=JSON.parse(localStorage.getItem(K)||'{}');
function out(){const r=P.filter(p=>S[p.k]&&S[p.k]!==p.d).map(p=>[p.a,p.b,S[p.k]].join(','));
document.getElementById('o').value='path_a,path_b,decision\\n'+r.join('\\n');
document.getElementById('n').textContent='ตอบหรือแก้แล้ว '+r.length+' คู่ จากทั้งหมด '+P.length+' คู่ | ส่วน ก. ยังไม่ตอบ '+P.filter(p=>!p.d&&!S[p.k]).length+' คู่';}
P.forEach(p=>document.getElementsByName(p.k).forEach(e=>{e.checked=e.value===(S[p.k]||p.d);
e.onchange=()=>{S[p.k]=e.value;localStorage.setItem(K,JSON.stringify(S));out()}}));out();"""


def css_tf(k):
    flip, rot = data.TRANSFORMS[k]
    return f"rotate({-90 * rot}deg)" + (" scaleX(-1)" if flip else "")


def main():
    cfg = data.load_config()
    p = data.classify_pairs(data.load_pairs(), cfg)
    p["section"] = "cos"
    p.loc[p.sift_ok, "section"] = "sift"
    p.loc[p.extra, "section"] = "extra"
    p = p[p.extra | (p.decision != "different") | (p.source == "user")]
    body, meta = [], []
    for key, title in SECTIONS:
        q = p[p.section == key]
        q = q.assign(cross=q.stage_a != q.stage_b).sort_values(["cross", "inliers"], ascending=False)
        body.append(f"<h2>{title} – {len(q)} คู่</h2>")
        for n, r in enumerate(q.itertuples(), 1):
            k = f"{key}{n}"
            meta.append({"k": k, "a": r.path_a, "b": r.path_b, "d": None if r.extra and r.source != "user" else r.decision})
            fig = "".join(
                f'<figure><img src="../../{html.escape(x)}" style="transform:{t}">'
                f"<figcaption>{Path(x).stem}<br><b>ป้ายระยะ {s}</b></figcaption></figure>"
                for x, s, t in ((r.path_a, r.stage_a, "none"), (r.path_b, r.stage_b, css_tf(r.tf))))
            radios = "".join(f'<label><input type="radio" name="{k}" value="{v}"> {t}</label>' for v, t in CHOICES)
            note = " <b>ป้ายต่างกัน</b>" if r.cross else ""
            body.append(f'<div class="p{" x" if r.cross else ""}"><div>คู่ที่ {n}{note} '
                        f"<small>similarity {r.cosine:.3f} · SIFT inliers {r.inliers}</small></div>"
                        f'<div class="i">{fig}</div><div>{radios}</div></div>')
    out = data.ROOT / "reports/contact_sheets/review.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        f'<!DOCTYPE html><html lang="th"><meta charset="utf-8"><title>ตรวจคู่ภาพแผลกดทับ</title><style>{CSS}</style>'
        "<h1>ตรวจคู่ภาพที่น่าสงสัย</h1><p>ดูภาพแล้วเลือกคำตอบใต้แต่ละคู่ ค่าที่เลือกไว้แล้วคือผลจากกฎ "
        "ภาพขวาอาจถูกพลิกหรือหมุนให้ตรงกับภาพซ้าย กรอบแดงคือป้ายระยะต่างกัน</p>"
        + "".join(body)
        + '<footer><span id="n"></span> คัดลอกข้อความในช่องนี้ส่งกลับในแชต<textarea id="o" readonly '
        'onclick="this.select()"></textarea></footer>'
        + f"<script>{JS % json.dumps(meta, ensure_ascii=False)}</script></html>", encoding="utf-8")
    print(p.section.value_counts().to_dict(), "cross-stage", int((p.stage_a != p.stage_b).sum()))


if __name__ == "__main__":
    main()
