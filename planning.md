# Provenance Guard — Planning & Specification

This document is the spec I wrote **before** building. It covers the architecture (Milestone 1) and the implementation-ready design decisions (Milestone 2).

---

## The path a submission takes (plain English)

A single piece of text travels through the system like this:

1. **Client → `POST /submit`.** A creator (or the platform on their behalf) sends a
   JSON body with `text` and `creator_id`. The Flask app is the front door.
2. **Rate limiter.** Before any work happens, Flask-Limiter checks the caller's IP
   against the configured limits. If they're over, the request is rejected with
   `429` and never touches the pipeline.
3. **Signal 1 — LLM classifier (Groq).** The raw text is sent to a Groq-hosted
   model with a structured prompt asking "does this read as human- or AI-written?"
   It returns a probability that the text is AI (0–1) plus a short rationale.
4. **Signal 2 — Stylometric heuristics (pure Python).** The same raw text is run
   through statistical measures (sentence-length variance, type-token ratio,
   punctuation density). These are folded into a single "AI-likeness" score (0–1).
5. **Confidence scoring.** The two signal scores are combined with a weighted
   average into one `p_ai` value, then mapped to an **attribution** label
   (`likely_ai` / `uncertain` / `likely_human`) and a **confidence** number that
   reflects how far the score sits from the uncertain middle.
6. **Transparency label.** The attribution + confidence are turned into
   plain-language label text — one of three variants — that the platform shows the
   reader.
7. **Audit log.** A structured JSON entry (content id, creator, timestamp, both
   signal scores, combined confidence, attribution, status) is appended to a
   SQLite-backed log.
8. **Response → client.** The endpoint returns `content_id`, `attribution`,
   `confidence`, the individual signal scores, and the `label`.

The **appeal flow** is shorter: `POST /appeal` takes a `content_id` and
`creator_reasoning`, flips that content's `status` to `under_review`, writes a new
audit-log entry that sits alongside the original decision, and returns a
confirmation.

### System components

| Component | Responsibility |
|-----------|----------------|
| Flask app (`app.py`) | HTTP surface, request validation, orchestration |
| Flask-Limiter | Per-IP rate limiting on `/submit` |
| `signal_llm()` | Signal 1 — Groq LLM AI-likeness score + rationale |
| `signal_stylometry()` | Signal 2 — stylometric AI-likeness score |
| `score_confidence()` | Combine signals → `p_ai`, attribution, confidence |
| `make_label()` | Map attribution/confidence → transparency label text |
| Audit log (SQLite `provenance.db`) | Durable structured record of every decision and appeal |

---

## 1. Detection signals

The system uses **two genuinely distinct signals** — one semantic, one structural.

### Signal 1 — LLM classification (Groq, `llama-3.3-70b-versatile`)

- **What it measures.** Holistic semantic and stylistic coherence. The model reads
  the text the way a knowledgeable human would and judges whether the phrasing,
  topic development, and "texture" read as machine-generated. It is asked to return
  a JSON object: `{"p_ai": 0.0–1.0, "rationale": "..."}`.
- **Output shape.** A float `p_ai` in `[0,1]` (probability the text is AI), plus a
  one-sentence rationale string used in the audit log.
- **Why the property differs between human and AI.** LLM output tends toward
  fluent, on-topic, evenly hedged prose with characteristic discourse markers
  ("Furthermore," "It is important to note"). A model trained on enormous text
  corpora is good at recognizing its own family's fingerprints.
- **Blind spot.** It is non-deterministic and can be fooled by (a) short texts where
  there's little signal, (b) lightly edited AI text that breaks the surface
  fingerprints, and (c) prompt-injection-style content. It also can't *quantify* its
  own uncertainty reliably — a confident-sounding wrong answer is possible. It costs
  a network round-trip and can fail/timeout.

### Signal 2 — Stylometric heuristics (pure Python)

- **What it measures.** Measurable statistical regularity of the writing. Three
  sub-metrics, each normalized to an "AI-likeness" contribution in `[0,1]`:
  1. **Sentence-length variance (burstiness).** Std-dev of sentence word counts.
     Low variance → uniform → more AI-like.
  2. **Type-token ratio (lexical diversity).** Unique words / total words. AI prose
     within a single passage is often *moderately* diverse but smooth; extreme
     values in either direction (very repetitive, or very high) are informative.
  3. **Punctuation density.** Punctuation marks per word. Human casual writing
     varies wildly (lots of dashes, ellipses, or almost none); AI tends to a
     "tidy," middle-of-the-road density.
- **Output shape.** A single float `style_ai` in `[0,1]`, computed as a weighted
  blend of the three sub-metrics, plus the raw sub-metrics for transparency.
- **Why the property differs.** Human writing is *bursty* and idiosyncratic —
  long sentences next to fragments, inconsistent punctuation, personal vocabulary.
  AI writing regresses toward the mean: even sentence lengths, smooth vocabulary,
  consistent punctuation.
- **Blind spot.** It is structural only — it has no idea what the text *says*. It
  misfires on (a) formal human writing (academic/legal prose is uniform and tidy,
  scoring AI-like) and (b) short texts where the statistics are unstable. It can be
  gamed by deliberately varying sentence length.

**Why pair them.** One is semantic (what the text means and how it reads), one is
structural (measurable shape). They fail in *different* situations, so combining
them is strictly more informative than either alone — when they agree, confidence is
high; when they disagree, the system correctly reports uncertainty.

---

## 2. Uncertainty representation

The pipeline produces a single **`p_ai`** (probability the text is AI) in `[0,1]`,
combined from the two signals:

```
p_ai = 0.6 * llm_p_ai + 0.4 * style_ai
```

The LLM is weighted higher (0.6) because semantic judgment is the stronger single
signal; stylometry (0.4) provides an independent structural check and pulls the
score when the two disagree.

**What a score means.** `p_ai = 0.6` means "the combined evidence leans toward AI,
but not decisively — roughly a 60/40 call." It is deliberately *not* rounded to a
binary verdict.

**Thresholds (attribution).**

| `p_ai` range | Attribution |
|--------------|-------------|
| `p_ai ≥ 0.65` | `likely_ai` |
| `0.35 < p_ai < 0.65` | `uncertain` |
| `p_ai ≤ 0.35` | `likely_human` |

**Confidence vs. probability.** `p_ai` is a *direction* (AI vs human). The
**`confidence`** number we surface is *how sure we are of that direction* — distance
from the uncertain midpoint (0.5), rescaled to `[0,1]`:

```
confidence = min(1.0, abs(p_ai - 0.5) * 2)
```

So `p_ai = 0.95` → confidence `0.90` (very sure it's AI); `p_ai = 0.05` → confidence
`0.90` (very sure it's human); `p_ai = 0.51` → confidence `0.02` (a coin flip). This
guarantees a 0.51 and a 0.95 produce meaningfully different labels — exactly the
requirement.

**Agreement bonus/penalty (calibration).** When the two raw signals strongly
disagree (|llm_p_ai − style_ai| > 0.5), we cap confidence at 0.5 and force the
attribution toward `uncertain` if it isn't already extreme — honest uncertainty
beats false precision. This is the false-positive safeguard (see below).

---

## 3. Transparency label design

Three variants, plain language, no jargon. The label is a dict with a `headline`,
`body`, and `confidence_pct` so the UI can render it however it likes.

**High-confidence AI** (`attribution == likely_ai`, `confidence ≥ 0.6`):
> **🤖 Likely AI-generated**
> Our analysis suggests this text was most likely produced with the help of AI
> tools (about {confidence_pct}% confidence). This is an automated estimate, not a
> certainty — the creator can appeal if they believe it's wrong.

**High-confidence human** (`attribution == likely_human`, `confidence ≥ 0.6`):
> **✍️ Likely human-written**
> Our analysis suggests this text was most likely written by a person (about
> {confidence_pct}% confidence). This is an automated estimate, not a guarantee.

**Uncertain** (everything else — `uncertain`, or low confidence at either end):
> **❓ Uncertain origin**
> We couldn't confidently tell whether this text was written by a person or
> generated by AI (only about {confidence_pct}% confidence either way). We're
> showing you this for transparency — treat the result as inconclusive.

The body text *changes with the score* (the percentage and the headline differ), so
a 0.51 and a 0.95 never produce the same label.

---

## 4. Appeals workflow

- **Who can appeal.** The creator of a classified piece of content (in this backend,
  anyone presenting a valid `content_id` — a real platform would gate this on auth
  tying `creator_id` to the logged-in user).
- **What they provide.** `content_id` (which decision they're contesting) and
  `creator_reasoning` (free text explaining why they believe it's misclassified).
- **What the system does on receipt.**
  1. Looks up the original decision by `content_id` (404 if unknown).
  2. Updates that content's `status` from `classified` → `under_review`.
  3. Writes a **new** audit-log entry of type `appeal` that carries the
     `appeal_reasoning` and references the original `content_id`, sitting alongside
     the original `classified` entry.
  4. Returns a confirmation: `{content_id, status: "under_review", message}`.
- **No automated re-classification** — a human reviewer decides.
- **What a reviewer sees in the queue.** `GET /log` (or a future `/appeals` view)
  shows, for each appealed item: the original attribution + confidence + both signal
  scores, the creator's reasoning, and the timestamps — everything needed to make a
  human call without re-running the pipeline.

---

## 5. Anticipated edge cases (where the system does poorly)

1. **Formal human writing scored as AI.** A finance/legal/academic paragraph (e.g.
   the "monetary policy and asset price inflation" sample) is uniform, tidy, and
   low-burstiness — exactly what the **stylometry** signal reads as AI. The LLM
   signal may partly rescue it, but the two can both lean AI, producing a false
   positive on a real human author. *Mitigation:* LLM weighted higher; agreement
   logic and the appeal path exist precisely for this person.

2. **Repetitive / simple-vocabulary poetry.** A poem with deliberate refrains and a
   small word set tanks the type-token ratio and flattens sentence-length variance,
   so **stylometry** screams "AI," while the content is deeply human. *Mitigation:*
   same as above — the LLM's semantic read and the uncertain band catch many of
   these, and appeals cover the rest.

3. **Lightly edited AI output (bonus).** AI text a human has tweaked breaks surface
   fingerprints; signals disagree, and the system correctly lands in `uncertain`
   rather than guessing.

### False-positive trace (a human writer misclassified)

A non-native English speaker submits a carefully formal personal essay. Stylometry
sees uniform sentences and tidy punctuation → `style_ai ≈ 0.7`. The LLM is less sure
→ `llm_p_ai ≈ 0.55`. Combined `p_ai ≈ 0.61` → lands in **`uncertain`** (below the
0.65 AI threshold), confidence ≈ 0.22 → the label says *"Uncertain origin … treat as
inconclusive,"* not an accusation. The creator reads the label, clicks appeal,
submits "I wrote this myself; I'm a non-native speaker and write formally." The
system flips status to `under_review`, logs the reasoning next to the original
scores, and a human reviewer resolves it. The design choices that make this humane —
LLM-weighted scoring, the uncertain band, distance-from-midpoint confidence, and the
appeal path — all flow from this scenario.

---

## API surface (the contract)

| Method | Path | Accepts | Returns |
|--------|------|---------|---------|
| `POST` | `/submit` | `{text, creator_id}` | `{content_id, attribution, confidence, signals:{llm, stylometry}, label, status}` |
| `POST` | `/appeal` | `{content_id, creator_reasoning}` | `{content_id, status:"under_review", message}` |
| `GET`  | `/log` | — (optional `?limit=`) | `{entries:[...]}` most-recent audit entries |
| `GET`  | `/health` | — | `{status:"ok"}` |

Error contract: `400` for missing/invalid fields, `404` for unknown `content_id` on
appeal, `429` when rate-limited, `502` if the LLM signal hard-fails after retries.

---

## Architecture

### Submission flow

```mermaid
flowchart TD
    A[Client] -->|"POST /submit {text, creator_id}"| B[Flask app]
    B -->|"check IP quota"| RL[Flask-Limiter]
    RL -->|"over limit"| E429[["429 Too Many Requests"]]
    RL -->|"raw text"| S1[Signal 1: Groq LLM]
    RL -->|"raw text"| S2[Signal 2: Stylometry]
    S1 -->|"llm_p_ai 0-1 + rationale"| SC[score_confidence]
    S2 -->|"style_ai 0-1 + sub-metrics"| SC
    SC -->|"combined p_ai, attribution, confidence"| L[make_label]
    L -->|"label text"| AL[(Audit log / SQLite)]
    SC -->|"scores + attribution"| AL
    AL -->|"content_id + full record"| R[["JSON response"]]
    R --> A
```

### Appeal flow

```mermaid
flowchart TD
    A[Creator] -->|"POST /appeal {content_id, creator_reasoning}"| B[Flask app]
    B -->|"lookup content_id"| DB[(Audit log / SQLite)]
    DB -->|"not found"| E404[["404 Not Found"]]
    DB -->|"original decision"| U[Update status -> under_review]
    U -->|"appeal_reasoning + ref to original"| AL[(Append appeal entry)]
    AL -->|"confirmation"| R[["JSON response: under_review"]]
    R --> A
```

**Narrative.** In the *submission flow*, raw text enters `POST /submit`, passes the
rate limiter, then fans out to both signals in parallel-conceptually; their scores
(`llm_p_ai`, `style_ai`) are combined by `score_confidence` into a single `p_ai`,
attribution, and confidence, which `make_label` turns into reader-facing text — and
every field is written to the SQLite audit log before the JSON response returns. In
the *appeal flow*, a creator posts a `content_id` and reasoning; the system looks up
the original decision, updates its status to `under_review`, appends an appeal entry
to the same audit log alongside the original record, and returns a confirmation.

---

## AI Tool Plan

I used Claude Code (an AI coding tool) to generate implementation code from the spec
sections below. For each implementation milestone:

### Milestone 3 — submission endpoint + first signal
- **Spec sections provided:** "Detection signals" (Signal 1), the API surface
  contract, and the submission-flow diagram.
- **What I asked it to generate:** the Flask app skeleton with a `POST /submit`
  route stub returning a hardcoded response, plus the `signal_llm()` function that
  calls Groq and returns `{p_ai, rationale}`.
- **How I verified:** called `signal_llm()` directly on a few obviously-AI and
  obviously-human strings and inspected the JSON before wiring it into the route;
  confirmed the route returns `content_id`, `attribution`, `confidence`, `label`.

### Milestone 4 — second signal + confidence scoring
- **Spec sections provided:** "Detection signals" (Signal 2), "Uncertainty
  representation" (the formulas and thresholds), and the submission-flow diagram.
- **What I asked it to generate:** `signal_stylometry()` and `score_confidence()`
  implementing the exact `0.6/0.4` blend, the threshold table, and the
  distance-from-midpoint confidence.
- **What I checked:** that the generated thresholds match this doc (AI tools often
  silently drift, e.g. using 0.5/0.5 weights or 0.6 cutoffs); ran the 4 calibration
  inputs and confirmed clearly-AI vs clearly-human produce well-separated scores.

### Milestone 5 — production layer
- **Spec sections provided:** "Transparency label design" (the three variants),
  "Appeals workflow," and both diagrams.
- **What I asked it to generate:** `make_label()` mapping confidence → the three
  variant texts, and the `POST /appeal` endpoint with status update + logging.
- **How I verified:** asked for all three label variants and diffed the text against
  this spec; submitted inputs hitting each confidence band to confirm all three are
  reachable; submitted an appeal and confirmed `status` → `under_review` and the
  `appeal_reasoning` appears in `GET /log`.
