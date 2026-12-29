#!/usr/bin/env python3
"""Collect benchmark outputs into RESULTS.md (Markdown, Russian)."""
import argparse
import glob
import json
import os
import re
import sys

LINEAR = re.compile(r"^blk\.\d+\.(attn_q|attn_k|attn_v|attn_output|ffn_gate|ffn_up|ffn_down)\.weight$")
ORDER = ["F16", "Q8_0", "Q4_K_M", "Q2_K", "IQ2_XXS"]
ZVD_LABEL = {
    "int8_control": "Контроль: INT8 тем же скриптом",
    "blk64_max": "ZVD, блок 64, шкала max/2",
    "blk64_p995": "ZVD, блок 64, шкала p99.5/2",
    "tau60": "ZVD, схема tau (60% нулей)",
    "row_mse": "ZVD, одна шкала на строку",
    "twostage": "ZVD, двухступенчатая схема Владимира (28.12)",
    "lloyd_s1": "ZVD, только 1-я ступень двухступенчатой схемы",
    "blk64_max_down": "ZVD блок 64 max/2, только ffn_down",
    "twostage_down": "ZVD двухступенчатая, только ffn_down (как в дуэли Qwen)",
}
ZVD_ORDER = ["blk64_max", "blk64_p995", "tau60", "row_mse", "lloyd_s1", "twostage",
             "blk64_max_down", "twostage_down", "int8_control"]


def linear_bpw(path, gguf):
    r = gguf.GGUFReader(path)
    b = n = 0
    for t in r.tensors:
        if LINEAR.match(t.name):
            b += int(t.n_bytes)
            n += int(t.n_elements)
    return 8.0 * b / n if n else float("nan")


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--llama-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(a.llama_dir, "gguf-py"))
    import gguf  # noqa: E402

    R = a.results
    env = dict(l.strip().split("=", 1) for l in open(os.path.join(R, "env.txt")) if "=" in l)

    ppl = {}
    for line in open(os.path.join(R, "perplexity.tsv")):
        name, p, e, path = line.rstrip("\n").split("\t")
        ppl[name] = (float(p), float(e), path)

    stats = {}
    for f in glob.glob(os.path.join(R, "zvd_stats_*.json")):
        s = json.load(open(f))
        stats[os.path.basename(f)[len("zvd_stats_"):-len(".json")]] = s

    kern = [json.loads(l) for l in open(os.path.join(R, "kernels.jsonl")) if l.strip()]
    max_thr = max(k["threads"] for k in kern)
    kz = {(k["format"], k["threads"]): k for k in kern}

    lb = {}
    try:
        for e in json.load(open(os.path.join(R, "llama_bench.json"))):
            fn = os.path.basename(e["model_filename"])
            key = next((t for t in ORDER if fn.endswith(f"-{t}.gguf")), fn)
            kind = "pp" if e["n_prompt"] > 0 else "tg"
            lb.setdefault(key, {})[kind] = (e["avg_ts"], e["stddev_ts"])
    except Exception as ex:  # noqa: BLE001
        print("llama-bench parse:", ex)

    f16_ppl = ppl["F16"][0]
    out = []
    w = out.append
    w("# Независимый бенчмарк ZVD-120D против форматов llama.cpp\n")
    w(f"Модель **{env.get('model')}**, процессор {env.get('cpu')}, потоков: {env.get('threads')}. "
      f"llama.cpp `{env.get('llama_tag')}`, код ZVD – коммит `{env.get('zvd_commit')}` без изменений. "
      f"Дата {env.get('date')}.\n")

    w("## 1. Качество и размер\n")
    w(f"Перплексия на WikiText-2 (контекст 512, {env.get('ppl_chunks')} фрагментов): чем меньше, тем лучше. "
      "Бит на вес – для линейных слоёв (attention и FFN), которые и сжимает ZVD.\n")
    w("| Формат | Бит на вес | Размер файла | Перплексия | Хуже F16 на | Примечание |")
    w("|---|---|---|---|---|---|")
    rows = []
    for t in ORDER:
        if t not in ppl:
            continue
        p, e, path = ppl[t]
        size = os.path.getsize(path) / 2**20 if os.path.exists(path) else None
        rows.append((t, linear_bpw(path, gguf) if os.path.exists(path) else None, size, p, e, ""))
    for mode in ZVD_ORDER:
        key = f"ZVD_{mode}"
        if key not in ppl or mode not in stats:
            continue
        p, e, _ = ppl[key]
        s = stats[mode]
        if mode == "int8_control":
            note = "проверка скрипта: должно совпасть с F16"
            rows.append((ZVD_LABEL[mode], None, None, p, e, note))
            continue
        note = f"нулей {s['zero_fraction']*100:.1f}%, косинус {s['cosine_similarity']:.4f}"
        if mode.endswith("_down"):
            note += "; бит на вес — только для ffn_down, остальные слои F16"
        if s.get("stage2_kept_fraction") is not None:
            note += f"; 2-я ступень сохранена в {s['stage2_kept_fraction']*100:.0f}% блоков"
        rows.append((ZVD_LABEL[mode], s["lgz4_bits_per_weight"], None, p, e, note))
    for name, bpw, size, p, e, note in rows:
        w(f"| {name} | {fmt(bpw)} | {fmt(size, 0) + ' МиБ' if size else '—'} | {p:.3f} ± {e:.3f} | "
          f"{(p / f16_ppl - 1) * 100:+.1f}% | {note} |")
    w("\nДля ZVD бит на вес посчитаны по раскладке LGZ-4 (маска, коды, служебные данные строк) плюс масштабы fp16, для двухступенчатой схемы – по раскладке хранения из дуэли Владимира. "
      "Активации в замере перплексии ZVD не квантуются, это в пользу ZVD. "
      "Строка «Контроль» прогоняет обычный INT8 (255 уровней) через тот же скрипт подмены весов: "
      "если она совпадает с F16, скрипт исправен и результат ZVD – свойство самой схемы.\n")

    w("## 2. Скорость линейных слоёв\n")
    if any("exact vs int reference: NO" in str(k.get("note", "")) for k in kern):
        w("> **Внимание: ядро ZVD (LGZ-4) выдаёт неверный результат.** Его ответ не совпадает с обычным "
          "целочисленным умножением тех же весов на те же входы, поэтому его скорость ниже показана только "
          "для справки: быстро посчитать неправильно ничего не стоит.\n")
    w("Все линейные слои модели подряд, одинаковые формы матриц. Генерация – батч 1 (один токен), "
      "промпт – батч 512. Время только матричных умножений, без attention и прочего.\n")
    w("| Формат | Бит на вес | Потоков | Генерация, мс/токен | Генерация, токенов/с | Промпт, токенов/с |")
    w("|---|---|---|---|---|---|")
    for f in ["Q8_0", "Q4_K_M", "Q2_K", "IQ2_XXS", "ZVD_LGZ4"]:
        for thr in sorted({k["threads"] for k in kern}):
            k = kz.get((f, thr))
            if not k:
                continue
            label = "ZVD (LGZ-4)" if f == "ZVD_LGZ4" else f
            w(f"| {label} | {k['bpw']:.2f} | {thr} | {k['tg_ms']:.2f} | {k['tg_tok_s']:.1f} | {k['pp_tok_s']:.1f} |")
    zk = kz.get(("ZVD_LGZ4", max_thr))
    if zk:
        w(f"\nПроверка ядра ZVD: {zk['note']}. Ядро ZVD не применяет масштабы весов, поэтому его время занижено.\n")

    if lb:
        w("## 3. llama.cpp целиком (llama-bench)\n")
        w("Полная модель со всеми слоями, токенов в секунду. Для ZVD такого замера нет: формат не встроен в llama.cpp.\n")
        w("| Формат | Промпт 512, токенов/с | Генерация 128, токенов/с |")
        w("|---|---|---|")
        for t in ORDER:
            if t in lb:
                pp = lb[t].get("pp", (0, 0))
                tg = lb[t].get("tg", (0, 0))
                w(f"| {t} | {pp[0]:.1f} ± {pp[1]:.1f} | {tg[0]:.1f} ± {tg[1]:.1f} |")
        w("")

    w("## 4. Критерий, заданный заранее\n")
    w("Схема ZVD проходит, если при перплексии не хуже эталонного 2-битного формата llama.cpp она даёт "
      f"**меньше бит на вес** или **более быструю генерацию** (замер ядер, потоков: {max_thr}).\n")
    w("| Вариант ZVD | Эталон | Перплексия не хуже | Меньше бит | Быстрее генерация | Итог |")
    w("|---|---|---|---|---|---|")
    yes = lambda b: "да" if b else "нет"  # noqa: E731
    for mode in ["blk64_max", "blk64_p995", "tau60", "row_mse", "lloyd_s1", "twostage"]:
        key = f"ZVD_{mode}"
        if key not in ppl or not zk or mode not in stats:
            continue
        multi = mode in ("twostage", "lloyd_s1")  # these use more than 2 bits per weight
        for ref in (["Q4_K_M", "Q8_0"] if multi else ["Q2_K", "IQ2_XXS"]):
            rk = kz.get((ref, max_thr))
            if ref not in ppl or not rk:
                continue
            q_ok = ppl[key][0] <= ppl[ref][0]
            smaller = stats[mode]["lgz4_bits_per_weight"] < rk["bpw"]
            if multi:  # our harness does not time this scheme (its kernel lives only inside his duel file)
                verdict = "ПРОШЁЛ" if q_ok and smaller else "не прошёл"
                w(f"| {ZVD_LABEL[mode]} | {ref} | {yes(q_ok)} | {yes(smaller)} | не замерялась | **{verdict}** |")
                continue
            faster = zk["tg_tok_s"] > rk["tg_tok_s"]
            verdict = "ПРОШЁЛ" if q_ok and (smaller or faster) else "не прошёл"
            w(f"| {ZVD_LABEL[mode]} | {ref} | {yes(q_ok)} | {yes(smaller)} | {yes(faster)} | **{verdict}** |")
    w("\nСкорость ZVD измерена для упаковки «блок 64, max/2». Для других вариантов доля нулей другая, "
      "скорость может немного отличаться. Двухступенчатую схему сравниваем с Q4_K_M и Q8_0, потому что "
      "по раскладке хранения Владимира она занимает около 7–8 бит на вес, а не 2.\n")

    with open(a.out, "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
