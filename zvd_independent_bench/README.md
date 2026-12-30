# Независимый бенчмарк ZVD-120D (29.12.2026, с треками e2e и router)

В бенчмарке два независимых теста («трека»). Код ZVD из репозитория Владимира подключается как библиотека и не меняется.

| Трек | Что проверяет | Время на GitHub |
|---|---|---|
| **e2e** (новый) | Сквозная дуэль `13.12_zvd_e2e_inference.cpp`: собственный прямой проход ZVD по всей модели BitNet против Microsoft bitnet.cpp — скорость при одинаковом числе запросов и совпадение ответов | около 40–60 минут |
| **router** | Дуэль «когнитивного театра» `13.12_zvd_cognitive_duel.cpp`: сколько работы ZVD на самом деле пропускает и что это делает с ответами | около 30–60 минут |
| **bitnet** | Заявления из дуэли `13.12_zvd_bitnet_158_duel.cpp`: ZVD против официального Microsoft bitnet.cpp на модели `microsoft/bitnet-b1.58-2B-4T` | около 1–1,5 часа |
| **qwen** | Качество, размер и скорость ZVD на Qwen2.5 против форматов llama.cpp, теперь вместе с двухступенчатой схемой из `13.12_zvd_qwen25_honest_duel.cpp` | около 2–3 часов |

## Что в архиве

| Файл | Что делает |
|---|---|
| `zvd_independent_bench/run_e2e.sh` | весь трек e2e |
| `zvd_independent_bench/e2e_prompts.py` | собирает его файл запросов ZVDP v2 (BoolQ — те же 200 вопросов с Hugging Face, что у него) |
| `zvd_independent_bench/e2e_scalefix.py` | делает диагностическую копию дуэли с одним исправлением: настоящим масштабом весов |
| `zvd_independent_bench/e2e_eval.py` | ответы Microsoft на те же запросы, оценка обоих его же проверкой |
| `zvd_independent_bench/summarize_e2e.py` | собирает `RESULTS_E2E.md` |
| `zvd_independent_bench/run_router.sh` | весь трек router |
| `zvd_independent_bench/router_prompts.py` | собирает тот же банк запросов, что дуэль, плюс правильные ответы |
| `zvd_independent_bench/zvd_router_budgets.cpp` | повторяет планировщик дуэли с неизменённым заголовком театра |
| `zvd_independent_bench/router_eval.py` | проверяет ответы модели при 128 шагах и при бюджетах ZVD |
| `zvd_independent_bench/summarize_router.py` | собирает `RESULTS_ROUTER.md` |
| `zvd_independent_bench/run_bitnet.sh` | весь трек bitnet от начала до конца |
| `zvd_independent_bench/bitnet_extract.py` | достаёт все 210 тернарных матриц из файла модели BitNet |
| `zvd_independent_bench/zvd_bitnet_vs_ggml.cpp` | сравнивает скорость ядра ZVD и ядер I2_S, TQ2_0, TQ1_0 |
| `zvd_independent_bench/summarize_bitnet.py` | собирает `RESULTS_BITNET.md` |
| `zvd_independent_bench/run_benchmark.sh` | весь трек qwen |
| `zvd_independent_bench/zvd_fakequant_gguf.py` | переводит веса Qwen в схемы ZVD для замера качества |
| `zvd_independent_bench/zvd_kernel_vs_ggml.cpp` | скорость ядра ZVD против ядер llama.cpp на Qwen |
| `zvd_independent_bench/summarize.py` | собирает `RESULTS.md` для трека qwen |
| `.github/workflows/zvd-independent-bench.yml` | запуск в GitHub Actions |

## Запуск в GitHub Actions

1. **Обновите форк:** на странице своего форка нажмите **Sync fork → Update branch**.
2. **Замените папку бенчмарка:** **Add file → Upload files**, перетащите папку `zvd_independent_bench` из архива целиком, **Commit changes**. Файлы с теми же именами заменятся.
3. **Замените workflow:** откройте `.github/workflows/zvd-independent-bench.yml`, нажмите карандаш, сотрите всё, вставьте содержимое одноимённого файла из архива, **Commit changes**.
4. **Запустите:** вкладка **Actions** → **ZVD independent benchmark** → **Run workflow**. Поля:
   - `track`: `e2e` (новый тест), `router`, `bitnet`, `qwen` или `all` (всё параллельно на разных машинах);
   - `model`: только для qwen, `Qwen/Qwen2.5-1.5B`;
   - `ppl_chunks`: только для qwen, `40`;
   - `llama_tag`: только для qwen, `b13586`.
5. **Результат:** страница запуска, раздел **Summary**, плюс архивы **zvd-bench-results-e2e**, **zvd-bench-results-router**, **zvd-bench-results-bitnet** и **zvd-bench-results-qwen** внизу страницы.

**Важно про процессор.** Быстрое ядро ZVD написано только под AVX-512 VNNI. GitHub выдаёт то Intel Xeon (AVX-512 есть), то AMD EPYC (нет). Если в шаге **CPU and compilers** жёлтое предупреждение «no AVX-512 VNNI», ZVD будет работать на медленном запасном пути. Такой запуск не годится для сравнения скорости: нажмите **Re-run all jobs**, пока не попадётся Intel.

## Трек e2e: что именно меряется

1. Microsoft bitnet.cpp собирается так же, как в его `zvd-e2e-real-duel.yml` (gcc, OpenMP, I2_S, TL2 выключен, его флаги `-march`). Его дуэль и инструменты Microsoft работают на одних и тех же библиотеках.
2. Файл запросов ZVDP v2 собирается так же, как в его workflow: первые 600 задач GSM8K и первые 200 вопросов BoolQ (validation) с Hugging Face.
3. Его дуэль запускается без изменений на тех же 2 физических ядрах и с тем же числом потоков, что в его workflow, и печатает все ответы.
4. Та же дуэль запускается ещё раз с одним исправлением: весам передаётся их настоящий масштаб. Дуэль вызывает `dequantize_row_i2_s` без четвёртого аргумента, поэтому масштаб каждой матрицы берётся случайный.
5. Microsoft отвечает на те же запросы так же: голый вопрос, жадный выбор, 32 токена. Оба оцениваются точной копией его проверки, и ответы сравниваются по одному.
6. Скорость Microsoft при 1 и при 64 одновременных запросах (`llama-batched-bench`). Его дуэль сравнивает ZVD с 64 запросами против Microsoft с одним.

Нужно около 12 ГБ памяти: его дуэль заводит KV-кэш на 5 ГБ. На GitHub памяти 16 ГБ.

## Трек router: что именно меряется

1. `router_prompts.py` собирает банк запросов `cognitive_prompts_1024.bin` тем же кодом, из тех же источников и с тем же зерном шума, что `zvd-cognitive-duel.yml`, и отдельно сохраняет правильные ответы.
2. `zvd_router_budgets` вызывает неизменённый `13.12_zvd_cognitive_theatre_v33.hpp` так же, как `plan_cognitive_swarm_chunk()`: бюджет шагов для каждого запроса, перераспределение в тройках, среднее по пачке из 64 агентов и включение «окна капитана», при котором считается половина строк каждой матрицы.
3. Тот же расчёт ещё дважды: с одним пробелом в конце каждого запроса и без подсказки `gl_inv`, которую дуэль ставит по названию набора данных.
4. Модель Qwen2.5-1.5B-Instruct (llama.cpp) отвечает на каждый запрос с 128 шагами, как сторона Microsoft в дуэли, и с бюджетами ZVD. Ответы сверяются с правильными ответами GSM8K и BoolQ.

Модель Microsoft BitNet для этой проверки не годится: с официальным файлом на текущем bitnet.cpp она зацикливается на задачах GSM8K. Арбитр от модели не зависит: он смотрит только на байты текста.

## Трек bitnet: что именно меряется

1. **Официальный Microsoft bitnet.cpp** скачивается с GitHub (коммит `0b341e5`) и собирается так же, как это делает его `setup_env.py` для x86: clang, формат I2_S, TL2 выключен.
2. С Hugging Face скачиваются тернарные веса модели и официальный файл Microsoft `ggml-model-i2_s.gguf`.
3. `bitnet_extract.py` распаковывает все **210** линейных матриц (q, k, v, o, gate, up, down × 30 слоёв) с их настоящими формами. Распаковка сверена с эталонной функцией из Hugging Face transformers, а наша упаковка I2_S побайтно совпадает с файлом Microsoft.
4. `zvd_bitnet_vs_ggml` умножает все 210 матриц на пакет из B векторов:
   - ZVD — теми же функциями, что и дуэль Владимира: `pack_matrix_polar_zero1`, `quantize_activations_cube27_polar`, `prepare_polar_u8_xor80`, `eval_polar_zero1_rows_3x8`;
   - Microsoft I2_S, а также TQ2_0 и TQ1_0 из llama.cpp — через `ggml_mul_mat`, как при настоящем инференсе.

   Пакеты: 1 (один пользователь генерирует текст), 64 («64 агента» Владимира), 512 (обработка промпта). Потоки: 1 и все. Квантование активаций входит во время у всех. Перед замером результат ZVD сверяется с обычным целочисленным умножением.
5. Тот же замер на 90 матрицах MLP — выборка самого Владимира.
6. Вся модель целиком на официальном bitnet.cpp: `llama-bench` (промпт 512, генерация 128) и `llama-batched-bench` с 64 параллельными последовательностями.

**Заранее заданный критерий.** Заявление «ZVD быстрее Microsoft в 1,38 раза» подтверждается, если на всех 210 матрицах при пакете 64 и всех потоках ZVD быстрее I2_S хотя бы в 1,2 раза, а при пакете 1 не медленнее.

## Трек qwen: что нового

Добавлены две схемы:

- **twostage** — точный перенос квантователя из `13.12_zvd_qwen25_honest_duel.cpp`. Первая ступень: порог обнуления, уровни ±1 и ±2, три прохода Ллойда–Макса. Вторая ступень: остаток с шагом 0,34 от первой, отбрасывается по «египетской» энергии. Размер считается по раскладке хранения Владимира: маски вееров, байты триплетов, пилоты, суммы Кирхгофа, float-масштаб на блок, смещения строк.
- **lloyd_s1** — только первая ступень, чтобы было видно, что даёт вторая.

Обе схемы меряются на всех линейных слоях и, как в дуэли Владимира, только на `ffn_down`. Двухступенчатая схема занимает около 7–8 бит на вес, поэтому её сравниваем с Q4_K_M и Q8_0, а не с 2-битными форматами.

## Запуск на своём компьютере

Нужен Linux x86-64, для честной скорости ZVD — процессор с AVX-512 VNNI. Mac с Apple Silicon не подходит. Понадобятся `git`, `cmake`, `g++` 11+, `clang`, `curl`, `unzip`, Python 3.10–3.12, около 15 ГБ на диске и 16 ГБ памяти.

```bash
cd Technology_constructor
python3 -m venv .venv && source .venv/bin/activate
bash zvd_independent_bench/run_e2e.sh           # трек e2e    -> zvd_bench_work/results_e2e/RESULTS_E2E.md
bash zvd_independent_bench/run_router.sh        # трек router -> zvd_bench_work/results_router/RESULTS_ROUTER.md
bash zvd_independent_bench/run_bitnet.sh        # трек bitnet -> zvd_bench_work/results_bitnet/RESULTS_BITNET.md
bash zvd_independent_bench/run_benchmark.sh     # трек qwen   -> zvd_bench_work/results/RESULTS.md
```

Настройки — переменными окружения, описаны в начале каждого скрипта (`THREADS`, `PPL_CHUNKS` (qwen), `BITNET_REF`, `MODEL`, `LLAMA_TAG`, `WORK`, `SKIP_ZVD_MODES`, `DOWN_ONLY_MODES`, `ROUTER_REQUESTS`, `ROUTER_LIMIT`, `E2E_THREADS`, `E2E_CHUNKS`).

## Оговорки

- Сравнивать имеет смысл только числа одного запуска: машины GitHub различаются.
- Энергию бенчмарк не меряет: на GitHub нет доступа к счётчикам питания. В дуэли Владимира энергия тоже не измерена, а вычислена по формуле из времени.
- В треке qwen активации для ZVD не квантуются — это в пользу ZVD.
