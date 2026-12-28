#!/usr/bin/env python3
"""Write RESULTS_BITNET.md (in Russian) from the files produced by run_bitnet.sh."""
import argparse
import json
import os
import re

NAMES = {"ZVD": "ZVD (полярный формат Владимира)", "i2_s": "I2_S (Microsoft, официальный)",
         "tq2_0": "TQ2_0 (llama.cpp)", "tq1_0": "TQ1_0 (llama.cpp)"}


def load_jsonl(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [json.loads(x) for x in f if x.strip()]


def read(p):
    return open(p).read() if os.path.exists(p) else ""


def kernel_table(rows, title, out):
    if not rows:
        out.append(f"_{title}: нет данных (см. логи)._\n")
        return {}
    fmts = []
    for r in rows:
        if r["format"] not in fmts:
            fmts.append(r["format"])
    keys = sorted({(r["threads"], r["batch"]) for r in rows})
    by = {(r["format"], r["threads"], r["batch"]): r for r in rows}
    out.append(f"### {title}\n")
    out.append("Время одного шага = все выбранные матрицы умножены один раз на пакет из B векторов "
               "(включая квантование активаций каждым движком). Меньше — лучше.\n")
    hdr = "| Потоки | Пакет B | " + " | ".join(f"{NAMES.get(f, f)}, мс" for f in fmts) + \
          " | ZVD быстрее I2_S в |"
    out.append(hdr)
    out.append("|" + "---|" * (len(fmts) + 3))
    ratios = {}
    for t, b in keys:
        cells = []
        for f in fmts:
            r = by.get((f, t, b))
            cells.append(f"{r['ms']:.1f}" if r else "—")
        z, i = by.get(("ZVD", t, b)), by.get(("i2_s", t, b))
        ratio = i["ms"] / z["ms"] if z and i else None
        ratios[(t, b)] = ratio
        rs = f"**{ratio:.2f}×**" if ratio else "—"
        out.append(f"| {t} | {b} | " + " | ".join(cells) + f" | {rs} |")
    out.append("")
    out.append("_Число больше 1 — ZVD быстрее официального I2_S, меньше 1 — медленнее._\n")
    return ratios


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.results
    env = dict(l.split("=", 1) for l in read(os.path.join(R, "env.txt")).splitlines() if "=" in l)
    allk = load_jsonl(os.path.join(R, "kernels_all210.jsonl"))
    mlp = load_jsonl(os.path.join(R, "kernels_mlp90.jsonl"))
    o = []
    o.append("# BitNet b1.58 2B-4T: ZVD против официального Microsoft bitnet.cpp\n")
    o.append(f"- Процессор: {env.get('cpu', '?')}; {env.get('avx2', '')}")
    o.append(f"- Потоки: {env.get('threads', '?')}; коммит ZVD: {env.get('zvd_commit', '?')}; "
             f"коммит BitNet: {env.get('bitnet_commit', '?')} (llama.cpp {env.get('bitnet_llama_commit', '?')})")
    o.append(f"- Дата: {env.get('date', '?')}")
    o.append("- Microsoft собран так же, как это делает его setup_env.py для x86: clang, формат I2_S, TL2 выключен.")
    o.append("- Веса: настоящие тернарные веса модели, все 210 матриц с их реальными формами "
             "(q/o 2560×2560, k/v 640×2560, gate/up 6912×2560, down 2560×6912). Наша упаковка I2_S "
             "побайтно совпадает с официальным файлом Microsoft ggml-model-i2_s.gguf.\n")
    if env.get("layers", "0") not in ("0", ""):
        o.append(f"> **Быстрая проверка:** взято слоёв: {env['layers']} из 30. "
                 "Для настоящего результата запустите без LAYERS.\n")
    if os.path.exists(os.path.join(R, "WARNING_no_avx512.txt")):
        o.append("> **Внимание:** у этого процессора нет AVX-512 VNNI. У ZVD для такого процессора есть только "
                 "медленный скалярный запасной путь, поэтому скорость ZVD здесь занижена. Перезапустите задачу, "
                 "чтобы GitHub выдал машину с AVX-512 (строка «Процессор» выше должна быть Intel Xeon).\n")

    o.append("## 1. Скорость матричных ядер\n")
    r_all = kernel_table(allk, "Все 210 матриц модели", o)
    r_mlp = kernel_table(mlp, "Только 90 матриц MLP (как в дуэли Владимира)", o)

    o.append("## 2. Размер и правильность\n")
    bpw = {}
    for r in allk:
        bpw.setdefault(r["format"], r["bpw"])
    if bpw:
        o.append("| Формат | Бит на вес |")
        o.append("|---|---|")
        for f, v in bpw.items():
            o.append(f"| {NAMES.get(f, f)} | {v:.2f} |")
        o.append("")
    exact = [r["note"] for r in allk if r["format"] == "ZVD"]
    if exact:
        o.append(f"- Ядро ZVD даёт точно тот же целочисленный результат, что и простое умножение на его же "
                 f"квантованных активациях: **{'да' if 'exact=YES' in exact[0] else 'НЕТ'}**"
                 + (" (путь AVX-512 VNNI)." if "avx512vnni" in exact[0] else
                    " (скалярный запасной путь)." if "scalar_fallback" in exact[0] else "."))
    for r in allk:
        m = re.search(r"cos_vs_zvd=([0-9.]+)", r.get("note", ""))
        if m:
            o.append(f"- Косинус выхода первой матрицы, {NAMES.get(r['format'], r['format'])} против ZVD: {float(m.group(1)):.5f}")
    o.append("- Все тернарные форматы хранят одни и те же веса без потерь; разница в выходе только из-за того, "
             "как каждый движок квантует активации (ZVD: ±63 и обнуление |x| < 0,05·rms; I2_S: ±127).\n")

    o.append("## 3. Вся модель целиком (официальный bitnet.cpp, файл Microsoft)\n")
    lb = read(os.path.join(R, "llama_bench.json"))
    try:
        for x in json.loads(lb):
            kind = f"обработка промпта {x['n_prompt']} токенов" if x.get("n_prompt") else f"генерация {x['n_gen']} токенов"
            o.append(f"- llama-bench, {kind}: **{x['avg_ts']:.1f} ток/с**")
    except Exception:
        o.append("- llama-bench: нет данных")
    bb = read(os.path.join(R, "batched_bench.log"))
    rows = [l for l in bb.splitlines() if re.match(r"^\|\s+\d+", l)]
    if rows:
        o.append("\nllama-batched-bench: 128 токенов промпта + 64 сгенерированных на каждую последовательность.\n")
        o.append("| Параллельных последовательностей | Промпт, ток/с | Генерация, ток/с | Всего, ток/с |")
        o.append("|---|---|---|---|")
        for l in rows:
            c = [x.strip() for x in l.strip("|").split("|")]
            # PP | TG | B | N_KV | T_PP | S_PP | T_TG | S_TG | T | S
            if len(c) >= 10:
                o.append(f"| {c[2]} | {c[5]} | {c[7]} | {c[9]} |")
        o.append("")
    ppl = re.findall(r"Final estimate: PPL = ([0-9.]+) \+/- ([0-9.]+)", read(os.path.join(R, "ppl_i2_s.log")))
    if ppl:
        o.append(f"- Перплексия официальной модели I2_S на WikiText-2 ({env.get('ppl_chunks', '?')} фрагментов): "
                 f"**{ppl[-1][0]} ± {ppl[-1][1]}**")
    o.append("")

    o.append("## 4. Проверка заявлений Владимира\n")
    nthr = max([r["threads"] for r in allk], default=None)
    z64 = r_all.get((nthr, 64)) if nthr else None
    z1 = r_all.get((nthr, 1)) if nthr else None
    m64 = r_mlp.get((nthr, 64)) if nthr else None
    o.append("Критерий, заданный заранее: заявление «ZVD быстрее Microsoft в 1,38 раза» подтверждается, если "
             "на **всех 210 матрицах** при пакете 64 и всех потоках ZVD быстрее I2_S хотя бы в 1,2 раза "
             "и при пакете 1 (один пользователь) не медленнее.\n")
    if z64 and z1:
        ok = z64 >= 1.2 and z1 >= 1.0
        o.append(f"- Пакет 64, все 210 матриц: ZVD / I2_S = **{z64:.2f}×**")
        o.append(f"- Пакет 1, все 210 матриц: ZVD / I2_S = **{z1:.2f}×**")
        if m64:
            o.append(f"- Пакет 64, только 90 матриц MLP: ZVD / I2_S = **{m64:.2f}×**")
        o.append(f"- Итог: **{'подтверждается' if ok else 'НЕ подтверждается'}**.\n")
    else:
        o.append("- Недостаточно данных для вывода.\n")
    o.append("Что этот тест не может подтвердить и почему:\n")
    o.append("- «Энергия на токен на 28 % меньше» — в дуэли энергия не измеряется, а вычисляется по формуле "
             "15 Вт на ядро × время + 64 пДж на байт. Поэтому её «выигрыш» — просто 1 − 1/ускорение, "
             "а не отдельный результат.")
    o.append("- «Память в 4 раза меньше» — это сравнение с INT8. Официальный I2_S тоже занимает 2 бита на вес "
             "(см. таблицу размеров), то есть по памяти ZVD и Microsoft равны.")
    o.append("- «Kirchhoff 90/90 PASS» и «cosine 0,9994» — проверки самосогласованности упаковки ZVD; они не "
             "говорят ничего о скорости по сравнению с Microsoft.")
    with open(a.out, "w") as f:
        f.write("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
