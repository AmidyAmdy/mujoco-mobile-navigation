import csv
import json
from statistics import mean
from mobile_navigation.simulation.scene import load

NAMES = {'easy':'Простая', 'medium':'Перегородки', 'deadend':'Тупик'}
MODES = (
    ('astar', 'A* + Pure Pursuit', '#00776b', 'none'),
    ('field', 'Потенциальные поля', '#c5540e', '9 5'),
    ('field-strong', 'Поля с усиленным отталкиванием', '#7242a6', '3 5'),
)


def build(folder):
    with (folder/'metrics.csv').open(encoding='utf-8-sig') as file:
        rows = list(csv.DictReader(file))
    cases, boxes, table = {}, {}, ''
    settings = []
    for mode, title, _, _ in MODES:
        configurations = {
            (row['influence_radius_m'], row['repulsion_gain'])
            for row in rows
            if row['mode'] == mode and row.get('influence_radius_m')
        }
        for radius, gain in sorted(configurations):
            radius = f"{float(radius):.2f}".replace('.', ',')
            gain = f"{float(gain):.2f}".replace('.', ',')
            settings.append(f'<p>{title} — радиус {radius} м, коэффициент {gain}.</p>')

    for scene, label in NAMES.items():
        m,d,ids,*_ = load(scene)
        boxes[label] = [[*d.geom_xpos[i,:2], *m.geom_size[i,:2]] for i in sorted(ids)]
        for mode, title, _, _ in MODES:
            group = [r for r in rows if r['scene']==scene and r['mode']==mode]
            if not group:
                continue
            good = [r for r in group if r['status']=='SUCCESS']
            def avg(key):
                return f'{mean(float(r[key]) for r in good):.2f}' if good else '—'
            values = [label, title, f'{len(good)} / {len(group)}', avg('seconds'), avg('length_m'),
                      sum(int(r['collisions']) for r in group),
                      f"{100*min(float(r['clearance_m']) for r in group):.1f}"]
            table += '<tr>'+''.join(f'<td>{x}</td>' for x in values)+'</tr>'
            for r in group:
                key = label+' · '+r['case']
                trace = json.loads((folder/f"{scene}_{r['case']}_{mode}.json").read_text())
                r['points'] = ' '.join(f'{x*100:.2f},{-y*100:.2f}' for x,y in trace)
                cases.setdefault(key,{'label':label})[mode] = r
    html = (
        TEMPLATE.replace('@ROWS', table)
        .replace('@FIELD_SETTINGS', ''.join(settings))
        .replace('@CASES', json.dumps(cases, ensure_ascii=False))
        .replace('@MODES', json.dumps(MODES, ensure_ascii=False))
        .replace('@BOXES', json.dumps(boxes))
    )
    (folder/'navigation.html').write_text(html, encoding='utf-8')


TEMPLATE = """<!doctype html><html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Навигация в MuJoCo</title>
<style>
body{margin:0 auto;padding:4vw;max-width:980px;background:#f3f6f7;color:#122d41;font:16px/1.5 system-ui}
h1{font-size:clamp(26px,4vw,42px);line-height:1.15;margin:12px 0}
small{font-weight:bold;letter-spacing:2px;color:#057565}
section,article{background:white;padding:20px;border-radius:16px;margin-top:18px;overflow:auto}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{text-align:right;padding:8px;border-bottom:1px solid #e4ecf1}
td:nth-child(-n+2),th:nth-child(-n+2){text-align:left}
td:nth-child(3){font-weight:bold}p{color:#425d6e;font-size:14px}
article{display:grid;grid-template-columns:1.15fr 1fr;gap:24px}svg{width:100%;background:#eef3f6}
select{font:inherit;padding:8px;border-radius:7px;width:100%}h2{margin:0 0 12px}
@media(max-width:670px){article{display:block}svg{margin-bottom:16px}}
</style>
<small>MUJOCO 3.5.0　 /　 СРАВНЕНИЕ РЕЖИМОВ</small>
<h1>Навигация мобильного робота</h1>
Агеносов Е. А. и Филатов Д. А. · ИТМО
<section><table><thead><tr><th>Карта</th><th>Алгоритм</th><th>Успехи</th><th>Время, с</th><th>Путь, м</th><th>Заезды со столкновением</th><th>Зазор, см</th></tr></thead><tbody>@ROWS</tbody></table>
<p>Время и путь усреднены по успешным заездам каждой строки. Прочерк означает отсутствие успехов. Первое столкновение завершает заезд. Зазор — минимальная нижняя оценка по всем заездам строки, с радиусом робота 17 см.</p>@FIELD_SETTINGS</section>
<article><svg id="map" viewBox="-310 -310 620 620"></svg><div>
<h2>Сравнение траекторий</h2><select id="pick" aria-label="Сценарий"></select>
<p>● Старт　 ◎ Цель　 ·　 Комната 6 × 6 м</p>
<div id="stats"></div><p>Цвета траекторий указаны справа. Линии построены по фактическим координатам центра робота с интервалом 0,1 с.</p></div></article>
<p>В каждом сценарии для всех режимов совпадают старт, начальный угол и цель. Успех требует попасть в радиус 10 см за 60 с без контактов. На первых двух картах робот движется из левой части комнаты в правую, на третьей робот целиком стартует внутри тупика, а цель расположена за его дальней стенкой. Расстояние между стартом и целью не меньше 2 м. A* использует карту с шагом 5 см и запасом 30 см, поля используют 36 лучей лидара. Выводы относятся к этим условиям и настройкам контроллеров.</p>
<script>
const data=@CASES, boxes=@BOXES, modes=@MODES, pick=document.querySelector('#pick');
for(const k of Object.keys(data))pick.add(new Option(k,k));
pick.value=Object.hasOwn(data,'Тупик · 1') ? 'Тупик · 1' : (Object.keys(data)[0] ?? '');
function show(){
const r=data[pick.value];
if(!r) return;
const first=modes.map(([mode])=>r[mode]).find(Boolean);
let svg=boxes[r.label].map(([x,y,w,h])=>`<rect fill="#41566a" x="${100*(x-w)}" y="${-100*(y+h)}" width="${200*w}" height="${200*h}"/>`).join('');
let info='';
for(const [mode,n,c,dash] of modes){
const v=r[mode];
if(!v) continue;
svg+=`<polyline fill="none" stroke="${c}" stroke-width="4" stroke-dasharray="${dash}" points="${v.points}"/>`;
const status={SUCCESS:'Цель достигнута',TIMEOUT:'Лимит времени',COLLISION:'Столкновение'}[v.status];
info+=`<b style="color:${c}">${n}</b><p>${status} · ${v.seconds} с<br>Путь ${(+v.length_m).toFixed(2)} м · до цели ${(+v.error_m).toFixed(3)} м</p>`;
}
document.querySelector('#map').innerHTML=svg+`<circle cx="${100*first.start_x}" cy="${-100*first.start_y}" r="7" fill="#192d41"/><circle cx="${100*first.goal_x}" cy="${-100*first.goal_y}" r="10" stroke="#192d41" stroke-width="4" fill="white"/><circle cx="${100*first.goal_x}" cy="${-100*first.goal_y}" r="4"/>`;
document.querySelector('#stats').innerHTML=info;
}
pick.onchange=show;show();
</script></html>"""
