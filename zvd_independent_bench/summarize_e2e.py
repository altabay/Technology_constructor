#!/usr/bin/env python3
"""Write RESULTS_E2E.md (in Russian) from the files produced by run_e2e.sh."""
import argparse
import json
import os
import re

KIND = {"boolq": "BoolQ", "gsm8k": "GSM8K", "gsm8k_hard": "GSM8K «трудные»"}


def read(p):
    return open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""


def one(t, n=90):
    t = " ".join(str(t).split())[:n].replace("`", "'")
    return t or "(пусто)"


def f(x, d="—"):
    try:
        return f"{float(x):.2f}"
    except (TypeError, ValueError):
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.results
    env = dict(l.split("=", 1) for l in read(os.path.join(R, "env.txt")).splitlines() if "=" in l)
    info = json.loads(read(os.path.join(R, "e2e_prompts_info.json")) or "{}")
    m = json.loads(read(os.path.join(R, "duel_e2e_metrics.json")) or "{}")
    mf = json.loads(read(os.path.join(R, "duel_scalefix_metrics.json")) or "{}")
    ans = [json.loads(l) for l in read(os.path.join(R, "duel_e2e_answers.jsonl")).splitlines() if l.strip()]
    ansf = [json.loads(l) for l in read(os.path.join(R, "duel_scalefix_answers.jsonl")).splitlines() if l.strip()]
    o = []
    w = o.append
    w("# Сквозная дуэль ZVD (13.12_zvd_e2e_inference.cpp) против Microsoft bitnet.cpp\n")
    w(f"- Процессор: {env.get('cpu', '?')}; потоков: {env.get('threads', '?')} на ядрах {env.get('cores', '?')} "
      f"(как в его workflow); память: {env.get('ram_gb', '?')} ГБ")
    w(f"- Коммит ZVD: {env.get('zvd_commit', '?')}; Microsoft bitnet.cpp: {env.get('bitnet_commit', '?')}, собран "
      f"как в его workflow (gcc, OpenMP, I2_S, TL2 выключен, `{env.get('arch', '')}`)")
    w(f"- Запросов: {len(ans)} ({env.get('chunks', '?')} пачки по 64); код дуэли не изменён; код выхода дуэли: "
      f"{env.get('duel_e2e_exit_code', '?')}")
    if env.get("modified_seqcap"):
        w(f"- **Внимание:** запуск на машине с малой памятью, длина контекста дуэли уменьшена до "
          f"{env['modified_seqcap']} (у него 512). Для отчёта запускайте на GitHub.")
    if info.get("boolq_source"):
        w(f"- BoolQ: {info['boolq_source']}; GSM8K: первые 600 задач, как в его workflow.")
    w("")

    w("## 1. Что показала сама дуэль\n")
    w("Второй столбец — та же дуэль с одним исправлением: весам передаётся их настоящий масштаб (см. раздел 4).\n")
    w("| Показатель | Дуэль как есть | С настоящим масштабом весов |")
    w("|---|---|---|")
    w(f"| Матриц упаковано / Кирхгоф | {m.get('kirchhoff', '—')} | {mf.get('kirchhoff', '—')} |")
    w(f"| Доля нулей в упакованных матрицах, % | {m.get('mean_vac', '—')} | {mf.get('mean_vac', '—')} |")
    w(f"| Косинус логитов ZVD и Microsoft на первом запросе (порог 0,990) | {m.get('logits_cosine', '—')} | "
      f"{mf.get('logits_cosine', '—')} |")
    w(f"| Все логиты конечные | {'да' if m.get('logits_finite') == '1' else 'НЕТ'} | "
      f"{'да' if mf.get('logits_finite') == '1' else 'НЕТ'} |")
    w(f"| Правильных ответов ZVD: GSM8K | {m.get('gsm8k', '—')} | {mf.get('gsm8k', '—')} |")
    w(f"| Правильных ответов ZVD: BoolQ | {m.get('boolq', '—')} | {mf.get('boolq', '—')} |")
    w(f"| Итог дуэли ALL_ZVD_E2E_DUEL_PASSED | {m.get('passed', '—')} | {mf.get('passed', '—')} |")
    w("")
    w("Доля нулей у самих весов BitNet около 42 %; с учётом нулевого заполнения строк и столбцов до "
      "кратных 3 и 256 упакованная доля чуть выше. Число намного больше значит, что веса при упаковке потерялись.\n")

    w("## 2. Скорость: с чем на самом деле сравнивается ZVD\n")
    bb = read(os.path.join(R, "batched_bench.log"))
    rows = {}
    for l in bb.splitlines():
        if re.match(r"^\|\s+\d+", l):
            c = [x.strip() for x in l.strip("|").split("|")]
            if len(c) >= 10:
                rows[int(c[2])] = {"pp": c[5], "tg": c[7]}
    w("| Что меряется | Генерация, токенов/с |")
    w("|---|---|")
    w(f"| Microsoft в его дуэли: 1 запрос за раз, 8 запросов | {f(m.get('ms_decode_tok_s'))} |")
    w(f"| ZVD в его дуэли: до 64 запросов одновременно | {f(m.get('zvd_decode_tok_s'))} |")
    w(f"| ZVD с настоящим масштабом весов, до 64 запросов | {f(mf.get('zvd_decode_tok_s'))} |")
    if rows:
        w(f"| Microsoft, llama-batched-bench, 1 запрос | {rows.get(1, {}).get('tg', '—')} |")
        w(f"| **Microsoft, llama-batched-bench, 64 запроса одновременно** | **{rows.get(64, {}).get('tg', '—')}** |")
    w("")
    w("Дуэль сравнивает ZVD, который обрабатывает до 64 запросов одновременно, с Microsoft, который в ней "
      "обрабатывает по одному запросу. Пакетная обработка сама по себе даёт кратный рост числа токенов в "
      "секунду. Честное сравнение — строки с одинаковым числом одновременных запросов.\n")
    cd = m.get("chunk_decode_tokens") or []
    if cd:
        full = 64 * 32 * len(cd)
        w(f"ZVD сгенерировал {sum(cd)} токенов из {full} возможных ({100 * sum(cd) / full:.0f} %): "
          "остальные запросы остановлены досрочно правилом «Гюйгенса» из театра, которое смотрит на номер "
          "токена, а не на смысл ответа.\n")

    w("## 3. Ответы: кто считает правильно\n")
    if ans:
        hasref = any("hf" in x for x in ans)
        w("Все отвечают одинаково: голый текст вопроса, жадный выбор, до 32 токенов. Оценка — точная копия "
          "проверки из его дуэли. **Эталон** — модель Microsoft в Hugging Face transformers: это реализация, "
          "которую Microsoft публикует вместе с весами.\n")
        byf = {x["idx"]: x for x in ansf}
        hdr = "| Набор | Запросов | ZVD как есть | ZVD с настоящим масштабом | Microsoft bitnet.cpp |"
        if hasref:
            hdr += " Эталон (transformers) |"
        w(hdr)
        w("|---|---|---|---|---|" + ("---|" if hasref else ""))
        for k in ("boolq", "gsm8k", "gsm8k_hard"):
            rs = [x for x in ans if x["kind"] == k]
            if rs:
                fx = sum(1 for x in rs if byf.get(x["idx"], {}).get("zvd_correct"))
                row = (f"| {KIND[k]} | {len(rs)} | {sum(1 for x in rs if x['zvd_correct'])} | "
                       f"{fx if ansf else '—'} | {sum(1 for x in rs if x['ms_correct'])} |")
                if hasref:
                    row += f" {sum(1 for x in rs if x.get('hf_correct'))} |"
                w(row)
        w("")
        if hasref:
            n = len(ans)
            w("Насколько ответы совпадают с эталоном (одинаковые веса, жадный выбор — у правильной реализации "
              "ответы почти всегда совпадают):\n")
            w("| Движок | Ответ совпал полностью | Совпали первые 3 слова |")
            w("|---|---|---|")
            for name, A, key in (("ZVD как есть", ans, "zvd"), ("ZVD с настоящим масштабом", ansf, "zvd"),
                                 ("Microsoft bitnet.cpp", ans, "ms")):
                if not A:
                    continue
                full = sum(1 for x in A if x.get(f"{key}_same_as_hf"))
                fw = sum(1 for x in A if x.get(f"{key}_first_word_as_hf"))
                w(f"| {name} | {full} из {len(A)} | {fw} из {len(A)} |")
            w("")
        w("Примеры (первые 4):\n")
        for x in ans[:4]:
            w(f"- **Вопрос:** {x['question'][:120]}")
            if "hf" in x:
                w(f"  - Эталон (transformers): `{one(x['hf'])}`")
            w(f"  - ZVD как есть: `{one(x['zvd'])}`")
            if x["idx"] in byf:
                w(f"  - ZVD с настоящим масштабом: `{one(byf[x['idx']]['zvd'])}`")
            w(f"  - Microsoft bitnet.cpp: `{one(x['ms'])}`")
        w("")
    else:
        w("_Нет данных (см. логи)._\n")

    w("## 4. Ошибка при чтении весов\n")
    w("Дуэль распаковывает веса через `ggml_get_type_traits(GGML_TYPE_I2_S)->to_float(data, out, n)` — "
      "указатель на функцию с тремя аргументами. В ggml Microsoft за ним стоит `dequantize_row_i2_s(x, y, n, "
      "i2_scale)` с **четвёртым** аргументом — масштабом тензора. Он не передаётся, поэтому каждая матрица "
      "умножается на случайное число из регистра процессора (неопределённое поведение): это может быть 0, "
      "отрицательное число или NaN, и результат зависит от компилятора и машины. Во втором столбце таблиц "
      "масштаб передаётся правильно; больше ничего в коде не менялось (`e2e_scalefix.py`).\n")
    w("## 5. Что проверяют «ворота» дуэли\n")
    w("Дуэль считает себя пройденной, если: упакованы все 210 матриц; косинус логитов на **одном** первом "
      "запросе не ниже 0,990; логиты конечные; доля правильных ответов **больше нуля**. Качество ответов "
      "Microsoft дуэль не оценивает, поэтому сравнить точность в ней нельзя; одного правильного ответа из 128 "
      "достаточно для прохождения.")
    with open(a.out, "w") as fo:
        fo.write("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
