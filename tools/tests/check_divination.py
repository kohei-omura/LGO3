"""占いの計算を、別の天文計算（PyEphem）と暦ライブラリ（lunar_python）で突き合わせる。
  pip install ephem lunar_python  →  node tools/tests/dump_divination.mjs /tmp/div.json  →  python tools/tests/check_divination.py /tmp/div.json
比べる物: 旧暦・六曜・月齢・四柱・九星（年月日）・月星座（2020〜2040年の全日）。
  月柱は、比較相手が中国時間（日本より1時間遅い）で節入りを決めるため、節入りが0時前後の日だけ1日ずれる（アプリの日本時間が正）。
  日九星は、比較相手が約11年半ごとの「閏」を扱わないため、その期間だけ違う。"""
import sys, json, ephem, math, datetime as dt, collections
from lunar_python import Solar
D = json.load(open(sys.argv[1])); H = dt.timedelta(hours=9)
day = lambda e: (ephem.Date(e).datetime() + H).date()
def lam(t): s = ephem.Sun(t); return math.degrees(ephem.Ecliptic(ephem.Equatorial(s.g_ra, s.g_dec, epoch=t), epoch=t).lon)
nm, e = [], ephem.Date('2018/11/1')
while e < ephem.Date('2042/3/1'): e = ephem.next_new_moon(e); nm.append(day(e)); e = ephem.Date(e + 1)
zq, t = {}, ephem.Date('2018/11/1'); prev = lam(t)
while t < ephem.Date('2042/3/1'):
    n = ephem.Date(t + 1); c = lam(n)
    if int(prev // 30) != int(c // 30):
        lo, hi, g = t, n, int(c // 30)
        for _ in range(30):
            m = ephem.Date((lo + hi) / 2)
            if int(lam(m) // 30) == g: hi = m
            else: lo = m
        zq[day(hi)] = g * 30
    t, prev = n, c
idx = lambda d: max(i for i, x in enumerate(nm) if x <= d)
ws, mon = [d for d, g in zq.items() if g == 270], {}
for a, b in zip(ws, ws[1:]):                       # 冬至を含む月 = 11月、中気の無い月 = 閏月
    i, j, num, used = idx(a), idx(b), 11, False
    for k in range(i, j):
        L = k > i and j - i == 13 and not used and not any(nm[k] <= z < nm[k + 1] for z in zq)
        if L: used = True
        elif k > i: num = num % 12 + 1
        mon[k] = (num, L)
R = ['先勝', '友引', '先負', '仏滅', '大安', '赤口']; N = '一二三四五六七八九'; bad = collections.defaultdict(list); age_mx = lon_mx = 0
for r in D['o']:
    y, m, d = map(int, r[0].split('-')); x = dt.date(y, m, d); k = idx(x); n, L = mon[k]; dd = (x - nm[k]).days + 1
    if r[1] != ('閏' if L else '') + f'{n}/{dd}': bad['旧暦'].append(r[0])
    if r[2] != R[(n + dd - 2) % 6]: bad['六曜'].append(r[0])
    noon = ephem.Date(dt.datetime(y, m, d, 3)); age_mx = max(age_mx, abs(noon - ephem.previous_new_moon(noon) - r[3]))
    mo = ephem.Moon(noon); lon = math.degrees(ephem.Ecliptic(ephem.Equatorial(mo.g_ra, mo.g_dec, epoch=noon), epoch=noon).lon)
    lon_mx = max(lon_mx, abs((lon - r[11] + 180) % 360 - 180))
    if int(lon // 30) != int(r[11] // 30) and min(lon % 30, 30 - lon % 30) > .06: bad['月星座'].append((r[0], round(lon, 2), r[11]))
    u = Solar.fromYmdHms(y, m, d, 12, 0, 0).getLunar()
    for nme, i, v in [('年柱', 4, u.getYearInGanZhiByLiChun()), ('月柱', 5, u.getMonthInGanZhi()), ('日柱', 6, u.getDayInGanZhi()), ('時柱', 7, u.getTimeInGanZhi()),
                      ('年九星', 8, u.getYearNineStar(2).getNumber()), ('月九星', 9, u.getMonthNineStar(2).getNumber()), ('日九星', 10, u.getDayNineStar().getNumber())]:
        if (r[i][0] if '九星' in nme else r[i]) != v: bad[nme].append((r[0], r[i], v))
print(f"{len(D['o'])}日  月齢の最大差 {age_mx:.3f}日  月の黄経の最大差 {lon_mx:.3f}°")
for k in ['旧暦', '六曜', '年柱', '月柱', '日柱', '時柱', '年九星', '月九星', '日九星', '月星座']: print(f'{k}: 不一致 {len(bad[k])}', bad[k][:3], bad[k][-1:] if len(bad[k]) > 3 else '')
ok = not any(bad[k] for k in ['旧暦', '六曜', '年柱', '日柱', '時柱', '年九星', '月星座']) and len(bad['月柱']) <= 11 and len(bad['月九星']) <= 11 and all(a[0][:4] in ('2020', '2031', '2032') for a in bad['日九星'])
print('✅ 合格' if ok else '❌ 不一致あり'); sys.exit(not ok)
