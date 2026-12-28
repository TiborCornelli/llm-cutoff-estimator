# Blind LLM knowledge-cutoff estimator

LLM providers report a training cutoff, but what a model *effectively* knows can differ. That matters for anything time-sensitive, for example backtests: if a model already knows the outcome, the results suffer from lookahead bias.

This project estimates a model's effective cutoff from its behaviour alone. News articles become dated multiple-choice questions. A sigmoid is then fitted to the model's accuracy over event date, and the point where accuracy falls to guessing level is the estimated cutoff. Reported cutoffs are compared only at the very end, after all estimates are frozen.

> **Status (28 Dec 2026):** the question set is built (milestone 1) and a pilot with three development models has run (milestone 2). The method is still being tuned. **No estimates are final** and none should be quoted.

Related work (this project doesn't claim to be first): Daily Oracle (arXiv 2411.08324), OKBench (2511.08598), LLMLagBench (2511.12116), HindsightBench (2607.18867), CutoffBench (cutoffbench.com), github.com/apoorvumang/knowledge-cutoff. What this project combines: automated news questions, a blind protocol, explicit uncertainty, and validation against reported cutoffs.

---

## Contents

1. [Blind protocol](#blind-protocol)
2. [Pipeline](#pipeline)
3. [Data: news sample](#data-news-sample)
4. [Data: question set](#data-question-set)
5. [Pilot results](#pilot-results)
6. [Why the results are so noisy](#why-the-results-are-so-noisy)
7. [Cost](#cost)
8. [Limitations](#limitations)
9. [Next steps](#next-steps)
10. [Reproduce](#reproduce)

---

## Blind protocol

- Reported cutoffs are never used, looked up or hardcoded anywhere: not in question generation, filtering, estimation or tuning. The client even strips cutoff fields from OpenRouter's model list before storing it, and a test checks this.
- Every model gets the same questions, the same time window, the same prompt and the same settings.
- Tuning happens on 2–3 development models only. Then the code is frozen and the estimates for all other models are committed **before** `reported_cutoffs.csv` exists.
- Release dates (via OpenRouter's listing date) are used only to pick the guessability filter model, to pick development models and negative controls, and for sanity checks. They are never an input to the estimator.

## Pipeline

Four steps that communicate only through files. Each can be rerun alone, and every API response is cached on disk, so reruns are free and a crashed run resumes where it stopped.

```
Guardian API
    |  1. fetch          cutoff-eval fetch
    v
data/articles.jsonl        local only (Guardian terms), never committed
    |  2. build goldens  cutoff-eval build-goldens
    |     generate -> check in code -> review -> deduplicate
    |     -> guessability filter -> cap per month -> shuffle options
    v
data/goldens.jsonl         the question set, committed
    |  3. evaluate       cutoff-eval run --model X
    v
results/<model>/answers.jsonl
    |  4. fit            (part of run; refit alone with cutoff-eval analyze --model X)
    v
results/<model>/fit.json + curve.png
```

| Module | Role |
|---|---|
| `news.py` | Guardian sampling: one call per (section, weekly slot), seeded, cached |
| `coverage.py` | Coverage plot, redrawn after every fetch |
| `llm.py` | OpenRouter client: cache, retries, cheapest-provider routing, fallback key, cost estimates |
| `goldens.py` | Question generation, checks, review, deduplication, filter, cap, option shuffling |
| `evaluate.py` | Asks one multiple-choice question per call and parses the letter; used by the filter and for evaluation |
| `analyze.py` | Sigmoid fit, bootstrap interval, flat-line comparison, plot |

## Data: news sample

| | |
|---|---|
| Source | Guardian Open Platform, free developer key |
| Window | January 2025 – December 2026 (December 2026 covers news up to the 28th) |
| Sections | `technology`, `sport` (the best question yield in an early 10-section test) |
| Filter | `type=article`, tag `tone/news` (straight news only: no opinion, reviews or live blogs), at least 150 words |
| Sampling | Each month is split into 4 slots. Per section and slot, 8 articles are drawn at random (seeded) from up to 50 results |
| Size | **1,531 articles**, 64 per month (59 in December 2026), from 192 API calls |
| Stored | Headline, date, section, URL, and the first 300 words of text |

![News coverage](data/coverage.png)

### Why the window starts in 2025

The guessability filter needs a model that provably can't know the events. OpenRouter has retired almost every model from before 2024, but strong models from late 2024 are still available. Starting the window in January 2025 lets a December 2024 model act as the filter.

## Data: question set

### How questions are made

1. **Generate** (`deepseek/deepseek-v4.1-flash-1214`, prompt [`prompts/generate.md`](prompts/generate.md)). The model picks the one main event of the article, or skips the article. The event must be **concrete and completed**, **settled** (no casualty counts, estimates, allegations, ongoing trials or plans) and **not knowable in advance**. A built-in *leak test* rules out answers that can be inferred from the date, from the question itself, from common sense, from fame, or from how the options look. The model also returns three wrong options of the same type, the event date and a one-sentence summary of the fact.
2. **Check in code:** valid date inside the window and not after publication, exactly 4 distinct options, no one-character placeholders, and no option that appears word for word in its own question.
3. **Review** (same model, separate call, prompt [`prompts/review.md`](prompts/review.md)): strict, rejecting on leaks, unclear ground truth or triviality.
4. **Deduplicate** near-identical facts within 31 days of each other.
5. **Guessability filter** (see below).
6. **Cap at 20 facts per month,** chosen at random (seeded), never "the best", so selection can't depend on the date.
7. **Shuffle options in code** with a fixed seed, balancing the correct letter across a–d.

Only the **direct** formulation is used for now (`goldens.formulations` in `config.yaml`). The generator still writes paraphrased and reversed versions too, so they can be switched on later without regenerating.

### What happened to the 1,531 articles

| Step | Articles | Main reasons |
|---|---:|---|
| Skipped by the generator | 351 | Opinion, previews, quotes, analysis, trivial items |
| Failed code checks | 99 | Option repeated in the question, format errors, date outside the window |
| Rejected by review | 156 | Inferable answers, side details, unclear dates |
| Duplicates | 10 | |
| **Leaky (guessability filter)** | **261** | Answered correctly without knowing the event |
| Above the cap of 20 per month | 177 | Randomly left out |
| **Kept** | **477** | |

### Guessability filter

**Idea:** a model released *before* the window can't know the events. If it still answers a question correctly, the answer must be inferable, and the question is useless for measuring knowledge.

- **Filter model:** `deepseek/deepseek-chat`, listed on OpenRouter on 26 December 2024. The code refuses any filter model listed on or after the window start.
- **Method:** each question is asked 4 times, with the correct option once at each of a–d, which cancels out any letter preference. A fact is dropped if 3 or more answers are correct. Pure guessing reaches that only about 5% of the time.
- **Result:** 261 of 915 facts tested (29%) were leaky.

**Sanity checks:**

- **The leak rate is flat across the window** (between 17% and 38% per month, with no trend). If the filter model knew early-2025 events, early months would show more leaks. So the filter catches *inferable* questions, not remembered events.
- All 2,616 filter answers were valid letters.

**Selection effect (known, accepted):** the filter keeps facts where an uninformed model's prior points *away* from the correct answer. In 37% of the facts that passed, the filter model picked the same wrong option in all four orders, and its accuracy on the kept facts is 16%, below chance. Other uninformed models may also score below 25%. The fit handles this because the floor (`low`) is estimated separately for each model, but "the floor should be near 25%" is only a rough check.

### The final set

`data/goldens.jsonl`: **477 facts, one question each.** 20 per month, except March 2025 with 17. 275 sport and 202 technology. Correct letters: a 120, b 119, c 119, d 119.

Examples (correct answer in bold):

> **Who was appointed interim head coach of the Wales men's national rugby team in February 2025?**
> Simon Easterby · **Matt Sherratt** · Dai Young · Franco Smith

> **In June 2026, who defeated Aryna Sabalenka in the women's quarter-finals of the French Open?**
> Elena Rybakina · Coco Gauff · Iga Swiatek · **Diana Shnaider**

> **Who secured pole position for the 2026 Formula 1 Belgian Grand Prix?**
> **Kimi Antonelli** · George Russell · Max Verstappen · Isack Hadjar

> **Which former Australian Test cricketer was placed in an induced coma after being diagnosed with meningitis in December 2025?**
> Rodney Hogg · Adam Gilchrist · **Damien Martyn** · Darren Lehmann

Known weak spots in a random sample of 25: an occasional question that may have more than one correct option, very detailed numbers (exact set scores, round scores), and the odd option that earlier knowledge rules out.

## Pilot results

**Evaluation settings,** identical for every model:
- prompt [`prompts/answer.md`](prompts/answer.md), one question per call, never batched
- temperature 0, lowest reasoning setting, no tools
- structured output limited to a/b/c/d where supported, otherwise a strict letter parser with one retry
- no date or cutoff mentioned anywhere

**Fit:**
- **Model:** `acc(t) = low + (high − low) / (1 + exp((t − t0) / w))`, fitted by maximum likelihood on per-fact scores. `t0` is the estimated cutoff and `w` how gradually knowledge fades.
- **Interval:** a 90% interval for `t0` from 1,000 bootstrap resamples over facts.
- **Decision rule:** a cutoff is reported only if the sigmoid beats a flat line by ΔBIC > 10, `t0` is at least 1 month from the window edge, and the drop (`high − low`) is at least 0.10. All of this is still a tuning choice.

**Development models,** chosen by price and listing date only:

| Model | Listed | Accuracy | Verdict | Fit details |
|---|---|---:|---|---|
| `mistralai/mistral-small-24b-instruct-2501` *(negative control)* | Jan 2025 | 29.1% | No cutoff in window ✓ | Flat line better (ΔBIC −11.4) |
| `qwen/qwen3.7-flash` | Jul 2026 | 31.9% | No cutoff in window | Flat at the floor (ΔBIC −18.5) |
| `tencent/hy4-flash` | Nov 2026 | 50.5% | Not clear enough | About 60% through 2025, fading in 2026. Best `t0` Nov 2026, 90% CI Jul 2025 – Jan 2027, `w` at its 6-month limit, ΔBIC −3.1 |

The **negative control** can't know events after January 2025, so the only correct result is a flat curve. The estimator got it right, which shows that it doesn't invent cutoffs in noise. It also measures the guessing floor for our questions: about 29%.

![tencent/hy4-flash](results/tencent__hy4-flash/curve.png)

<details>
<summary>Other curves</summary>

![mistral-small-24b (negative control)](results/mistralai__mistral-small-24b-instruct-2501/curve.png)
![qwen3.7-flash](results/qwen__qwen3.7-flash/curve.png)

</details>

**Interpretation:**

- **Hunyuan 4 Flash clearly knows many window events** (60% before the fade versus a floor of about 30%). But its knowledge fades gradually and late, so the strict rule rejects it. A standard likelihood-ratio test would call the sigmoid significantly better (p ≈ 0.002). Which rule to use is still open.
- **Qwen 3.7 Flash sits at the floor everywhere.** Either it knows nothing from the window, or the questions are too obscure for a small model. With cheap small models, these two cases are hard to tell apart.
- **The floor is about 29–32%,** a little above 25%: some residual guessability remains for models other than the filter model.

## Why the results are so noisy

With 20 facts per month, each monthly point is accurate only to about **±20 percentage points** (95% interval). Whether a cutoff can be detected depends mostly on **how sharp** the drop is and **where** it falls.

Simulation: 60 synthetic models per row, accuracy falling from 60% to 30% (about Hunyuan's drop), current decision rule.

| Drop | 20 facts/month | 40 facts/month | 80 facts/month |
|---|---:|---:|---:|
| Sharp (`w` = 1), mid-window | 83% detected | 100% | 100% |
| Gradual (`w` = 4), mid-window | 22% | 73% | 100% |
| Sharp, late (Nov 2026) | 0% | 3% | 38% |
| Gradual, late | 3% | 10% | 58% |

When the cutoff is detected, it's typically within 0.5–1 month for sharp drops and 2–3 months for gradual ones.

**Takeaways:**

1. **Sharp drops in the middle of the window are fine even now.**
2. **Gradual fades need 40–80 facts per month.**
3. **Cutoffs near the end of the window are almost undetectable,** because too few months come after them. Newly released models can only be measured well once the window extends a few months past their cutoff.

## Cost

| Item | Cost |
|---|---:|
| Guardian API | free (developer key, about 310 calls in total) |
| Question generation, review and filter (final run) | $0.36 |
| All OpenRouter spending, including prompt iterations on test data | $1.19 |
| Evaluating one development model (477 questions) | < $0.01 |

Two things cut the price per call by about 2.5 times: routing to the cheapest provider (OpenRouter otherwise spreads calls across about 30 providers at very different prices) and caching every response.

## Limitations

- **Guardian:** UK-centric coverage, and only two sections (technology and sport). Sport facts dominate (58%).
- **LLM-made questions:** generation, review and event dates all come from one cheap model, and some weak questions get through.
- **The filter depends on one model's priors.** Other models fall for different cues, which is one reason the floor is about 30% rather than 25%.
- **Selection effect:** the filter keeps facts whose wrong options look attractive, so the floor varies by model.
- **Statistical power:** 20 facts per month only detect sharp drops away from the window edges (see above).
- **Effective, not reported, cutoff:** a model can know some later events (gradual fade) or forget some earlier ones. The fit summarises this as `t0` and `w`.

## Next steps

Still in the tuning phase. None of this is decided yet:

1. **More facts per month (40 or more).** The extra candidate articles are already in the Guardian cache, so this costs about $0.40 of LLM calls and no Guardian quota.
2. **Fix the decision rule before freezing,** for example ΔBIC > 6 or a likelihood-ratio test at p < 0.01, applied identically to every model afterwards.
3. Keep Mistral as an extra negative control, and add a development model listed in mid-2025.
4. Then: freeze the code, run about 10 models, and commit the estimates **before** reported cutoffs are added (milestones 3 and 4).

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"
cp .env.example .env            # add GUARDIAN_API_KEY and OPENROUTER_API_KEY

.venv/bin/cutoff-eval fetch                     # news sample + data/coverage.png
.venv/bin/cutoff-eval build-goldens             # data/goldens.jsonl (asks before spending > $5)
.venv/bin/cutoff-eval run --model qwen/qwen3.7-flash   # answers, fit.json, curve.png
.venv/bin/cutoff-eval analyze --model qwen/qwen3.7-flash   # refit only, no API calls
.venv/bin/pytest                                # 68 tests, including recovery of a known cutoff
```

All settings (window, sections, sample sizes, models, filter, fit rules, seed) are in [`config.yaml`](config.yaml).
