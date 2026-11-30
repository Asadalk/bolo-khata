# Long-conversation evaluation

56 conversations (28 development + 28 fresh), each 100+ messages, 14 speaking styles x 2: standard Hindi, Hinglish,
Hindi+English mix, Bhojpuri, Maithili/Bihari, Haryanvi, Rajasthani/Marwari, Bambaiya, Hyderabadi Dakhni, Punjabi-Hindi,
formal/polite, terse, Indian English, short casual English. A ground-truth simulator (`nlu/scenario.py`) knows the true
ledger, so every message has an expected outcome (execute / read back and ask / answer / re-ask / ask for the missing
name or amount / do nothing), and the harness (`nlu/run_convs.py`) also checks the ledger afterwards, the pending
question and the numbers spoken in the reply. Wording comes from phrase banks written by a local LLM
(`nlu/dialect_bank_gen.py`) with placeholders for names and amounts.

Verdicts: **exact** (did exactly what the spec says) | **cautious** (asked "is that right?" instead of acting: safe,
only friction) | **missed** (did nothing / "didn't understand": safe, user repeats) | **wrong_ask / wrong_answer /
wrong_confirm** (asked, answered or read back something not requested; nothing saved) | **wrong_write** (the book
changed in a way the spec says it should not).

Offline keyless mode (what `docker compose up` runs), "forced" run (state reset to the expected one after each message,
so each message is scored on its own):

| suite | messages | exact | cautious | missed | wrong ask/answer/read-back | wrong write |
|---|---|---|---|---|---|---|
| development (used while fixing bugs) | 2,809 | 60.9% | 24.1% | 8.4% | 6.5% | 0 |
| **fresh** (new generation run, new seeds, never tuned on) | 2,806 | **51.2%** | 24.6% | 14.3% | 9.8% | 3 (0.1%) * |

\* All three are the line "है सा, ठीक है" ("yes, okay") that the phrase generator wrote for a "no" message; the app
treating it as a yes is correct. We found no genuine wrong write in the fresh suite.

With a large local LLM as a fourth judge ("full" mode, 14 development conversations, 1,405 messages, earlier code):
73.1% exact.

Real bugs this suite found and we fixed (all covered by the numbers above): a name matched to a different customer
("Meena" crediting "Imran"; "shabd" crediting "Shabnam"), a new customer overwriting an existing account with the same
consonant key, "ruko ji" / "haan, nakko" confirming a pending entry, quantity dropped from "4 x 40", neighbouring
words joined into a name, "hisaab band kar" and "cash box mein daal diya" read as credit.

Known weak spots (shown by the per-type tables, `python nlu/analyze_convs.py <results>`): payment phrasings in dialect
("reduce / settle / cancel") often get a read-back instead of an immediate save; pronoun references outside a short
list; undo; several instructions in one sentence; long hedged yes-answers containing "nahi" are re-asked on purpose.

Honest limits: dialect text is LLM-written and not checked by native speakers; about 1 in 6 test labels is arguable;
voices are synthetic in the speech tests; the "free" run (errors cascade through a whole conversation) is much harsher.

Reproduce:
```bash
python nlu/dialect_bank_gen.py                      # phrase banks (needs a local LLM at LOCAL_LLM_URL)
python -c "from nlu.scenario import build_all; build_all()"
python nlu/run_convs.py --mode offline --run forced
python nlu/analyze_convs.py samples/convs_offline_forced.jsonl
# fresh suite: CONV_BANK=dialect_test2.json CONV_SEED=500 CONV_DIR=convs_fresh  (then --dir nlu/data/convs_fresh)
```
