#!/usr/bin/env python3
"""Write RESULTS_ROUTER.md (in Russian) from the files produced by run_router.sh."""
import argparse
import collections
import csv
import json
import os

KIND = {"boolq": "BoolQ (вопросы да/нет)", "gsm8k": "GSM8K (задачи по математике)",
        "gsm8k_medium": "GSM8K, средние задачи", "gsm8k_long": "GSM8K, длинные задачи", "noise": "случайный шум (hex)"}
ORDER = ["boolq", "gsm8k", "gsm8k_medium", "gsm8k_long", "noise"]


def tsv(p):
    return list(csv.DictReader(open(p), delimiter="\t")) if os.path.exists(p) else []


def pct(a, b):
    return f"{100.0 * a / b:.0f} %" if b else "—"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = a.results
    meta = json.load(open(os.path.join(R, "router_prompts.json")))
    info = json.load(open(os.path.join(R, "router_prompts_info.json")))
    env = dict(l.split("=", 1) for l in open(os.path.join(R, "env.txt")).read().splitlines() if "=" in l)
    B = {v: tsv(os.path.join(R, f"budgets_{v}.tsv")) for v in ("as_is", "space", "no_hint")}
    rows = B["as_is"]
    kind_of = lambda r: meta[int(r["bank_idx"])]["kind"]
    o = []
    w = o.append
    w("# «Когнитивный театр» ZVD: что он на самом деле делает\n")
    w(f"- Коммит ZVD: {env.get('zvd_commit', '?')}; процессор: {env.get('cpu', '?')}; потоков: {env.get('threads', '?')}")
    w(f"- Запросов: {len(rows)} (как в дуэли: {len(rows) // 64} пачки по 64 агента); модель для проверки ответов: "
      f"{env.get('model', '?')}, жадное декодирование.")
    w("- Банк запросов собран тем же кодом и из тех же источников, что в `zvd-cognitive-duel.yml`; "
      "бюджеты шагов посчитаны тем же заголовком `13.12_zvd_cognitive_theatre_v33.hpp` по той же арифметике, "
      "что в `plan_cognitive_swarm_chunk()`.\n")
    if info.get("boolq_is_fallback_4_questions"):
        w("> **Источник BoolQ в дуэли не работает** (адреса на raw.githubusercontent.com отвечают 404). Дуэль "
          "молча подставляет 4 запасных вопроса, поэтому все запросы «BoolQ» — это 4 одинаковых вопроса "
          "по кругу.\n")

    w("## 1. Сколько шагов получает каждый запрос\n")
    w("Microsoft в дуэли выполняет **128 шагов** для каждого запроса. ZVD — столько, сколько назначит арбитр.\n")
    levels = sorted({int(r["agent_budget"]) for r in rows} | ({0} if not info.get("bank_version") else set()))
    w("| Тип запроса | Запросов | " + " | ".join("0 шагов (отказ)" if v == 0 else str(v) for v in levels) + " |")
    w("|---|---|" + "---|" * len(levels))
    for k in ORDER:
        rs = [r for r in rows if kind_of(r) == k]
        if not rs:
            continue
        c = collections.Counter(int(r["agent_budget"]) for r in rs)
        w(f"| {KIND[k]} | {len(rs)} | " + " | ".join(str(c[v]) for v in levels) + " |")
    w("")
    call = collections.Counter(int(r["agent_budget"]) for r in rows)
    lv = sorted(call)
    new_ver = bool(info.get("bank_version"))
    fast, deep, search = (12, 36, 72) if new_ver else (24, 64, 128)
    w(f"В формате строки «Arbiter» из лога дуэли: veto={call[0]} fast={call[fast]} deep={call[deep]} "
      f"search={call[search]}. Если эти числа совпадают с вашим логом, наш повтор планировщика точный.\n")
    chunks = collections.OrderedDict()
    for r in rows:
        chunks.setdefault(int(r["req_id"]) // 64, []).append(r)
    work_ms = work_zvd = 0.0
    w("Фактически дуэль запускает одно и то же число шагов для всей пачки из 64 агентов — среднее по пачке:\n")
    w("| Пачка | Шагов у Microsoft | Шагов у ZVD | Окно «капитана» (половина строк) | Доля работы ZVD |")
    w("|---|---|---|---|---|")
    for ci, rs in chunks.items():
        steps = int(rs[0]["chunk_steps"])
        c = collections.Counter(int(r["agent_budget"]) for r in rs)
        window = (not new_ver) and c[24] > c[64] + c[128]
        frac_rows = (1278 / 2560) if window else 1.0  # aligned half of 2560 rows, as in the duel
        share = steps * frac_rows / 128.0
        work_ms += 128.0
        work_zvd += steps * frac_rows
        w(f"| {ci + 1} | 128 | {steps} | {'да' if window else 'нет'} | {share * 100:.1f} % |")
    ratio = work_ms / work_zvd if work_zvd else 0
    steps_list = [int(rs[0]["chunk_steps"]) for rs in chunks.values()]
    w("")
    w(f"**ZVD выполняет в {ratio:.1f} раза меньше умножений, чем Microsoft.** «Эффективная скорость» и "
      "«TOTAL GAIN» в дуэли делят полный объём работы Microsoft на время ZVD, то есть засчитывают ZVD "
      "работу, которую он не делал. Если само ядро ZVD быстрее на 10–16 % (трек bitnet), то дуэль покажет "
      f"примерно {ratio * 1.10:.1f}–{ratio * 1.16:.1f}× «выигрыша», почти целиком за счёт пропущенной работы.\n")

    w("## 2. На что реагирует арбитр\n")
    n = len(rows)
    ch_space = sum(1 for x, y in zip(rows, B["space"]) if x["agent_budget"] != y["agent_budget"])
    ch_hint = sum(1 for x, y in zip(rows, B["no_hint"]) if x["agent_budget"] != y["agent_budget"])
    w(f"- Добавили к тексту запроса **один пробел в конце**: бюджет изменился у **{ch_space} из {n}** "
      f"запросов ({pct(ch_space, n)}). Смысл вопроса при этом не меняется.")
    if not new_ver:
        w(f"- Убрали подсказку `gl_inv`, которую дуэль ставит каждому запросу заранее по тому, из какого набора "
          f"данных он взят: бюджет изменился у **{ch_hint} из {n}** ({pct(ch_hint, n)}).")
        if B["no_hint"]:
            c = collections.Counter(int(r["agent_budget"]) for r in B["no_hint"] if kind_of(r) == "boolq")
            w(f"  Без подсказки вопросы BoolQ получают: 0 шагов — {c[0]}, 24 — {c[24]}, 64 — {c[64]}, "
              f"128 — {c[128]}.")
        nz = [r for r in rows if kind_of(r) == "noise" and int(r["agent_budget"]) > 0]
        w(f"- Случайный шум (256 байт hex) пропускается к генерации в {len(nz)} случаях, при этом все длинные "
          "задачи GSM8K получают отказ.")
    else:
        w("- Подсказки `gl_inv` больше нет (у всех запросов 0), шума в банке нет — это правильные изменения.")
        for k in ("boolq", "gsm8k"):
            rs = [r for r in rows if kind_of(r) == k]
            if rs:
                avg = sum(int(r["triad_budget"]) for r in rs) / len(rs)
                c = collections.Counter(int(r["agent_budget"]) for r in rs)
                w(f"- {KIND[k]}: {', '.join(f'{v} шагов — {c[v]}' for v in sorted(c))}; в среднем {avg:.0f} шагов "
                  "после перераспределения в тройках.")
        w("  Если бы арбитр различал трудность, задачам по математике доставалось бы заметно больше шагов, чем "
          "вопросам да/нет.")
    w("- Арбитр не запускает модель: он считает хеши и биты байтов текста. «Проверка» "
      "(`record_verification_feedback`) получает в качестве результата вердикт самого арбитра, а не "
      "проверку ответа.\n")

    ans = [json.loads(l) for l in open(os.path.join(R, "answers.jsonl"))] if os.path.exists(
        os.path.join(R, "answers.jsonl")) else []
    w("## 3. Что это делает с ответами\n")
    if ans:
        w("Одна и та же модель отвечает на те же запросы с разным числом шагов генерации. "
          "Подсчитаны правильные ответы.\n")
        w("| Тип запроса | Запросов | Microsoft: 128 шагов | ZVD: шаги пачки (как в дуэли) | ZVD: бюджет запроса |")
        w("|---|---|---|---|---|")
        tot = collections.Counter()
        for k in [k for k in ORDER if k != "noise"]:
            rs = [x for x in ans if x["kind"] == k and "ms128" in x]
            if not rs:
                continue
            c = {m: sum(1 for x in rs if x[m]["correct"]) for m in ("ms128", "zvd_chunk", "zvd_agent")}
            for m in c:
                tot[m] += c[m]
            tot["n"] += len(rs)
            w(f"| {KIND[k]} | {len(rs)} | {c['ms128']} ({pct(c['ms128'], len(rs))}) | "
              f"{c['zvd_chunk']} ({pct(c['zvd_chunk'], len(rs))}) | {c['zvd_agent']} ({pct(c['zvd_agent'], len(rs))}) |")
        w(f"| **Всего** | {tot['n']} | **{tot['ms128']} ({pct(tot['ms128'], tot['n'])})** | "
          f"**{tot['zvd_chunk']} ({pct(tot['zvd_chunk'], tot['n'])})** | "
          f"**{tot['zvd_agent']} ({pct(tot['zvd_agent'], tot['n'])})** |")
        w("")
        w(("«Бюджет запроса» с 0 шагов означает, что модель вообще не отвечает. " if not new_ver else "") +
          "Модель выбрана небольшая, "
          "поэтому абсолютная точность невысокая; важна разница между столбцами при одной и той же модели. "
          "Арбитр не зависит от модели: он смотрит только на байты текста.\n")
    else:
        w("_Нет данных (см. логи)._\n")

    w("## 4. Вывод\n")
    w(f"- Ускорение в дуэли «когнитивного театра» получено не за счёт более быстрого вычисления, а за счёт того, "
      f"что ZVD делает в {ratio:.1f} раза меньше работы"
      + (": генерирует меньше токенов и в части пачек считает только половину выходов каждой матрицы."
         if not new_ver else f": выполняет {min(steps_list)}–{max(steps_list)} шагов на пачку вместо 128.")
      + " Microsoft при этом заставляют выполнять полные 128 шагов.")
    if new_ver:
        w("- Решение «сколько думать» принимается по хешам байтов текста, а не по содержанию вопроса или ответу "
          f"модели: распределение шагов почти одинаково для вопросов да/нет и задач по математике, а один "
          f"пробел меняет бюджет у {pct(ch_space, n)} запросов.")
    else:
        w("- Решение «сколько думать» принимается по хешу текста и заранее проставленной метке набора данных, "
          "а не по содержанию вопроса или ответу модели. Отказ получают как раз самые трудные задачи.")
    w("- Если Microsoft дать те же бюджеты, он получит такое же «ускорение». Честное сравнение — одинаковая "
      "работа (трек bitnet) плюс проверка качества ответов, как в таблице выше.")
    with open(a.out, "w") as f:
        f.write("\n".join(o) + "\n")


if __name__ == "__main__":
    main()
