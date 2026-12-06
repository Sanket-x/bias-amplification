# Bias Amplification through Learned Language Representations

CSET400C capstone project, Bennett University. The website and audit dashboard compare occupation predictions from paired synthetic profiles. They cover gender pronouns, English–Hinglish variation, and metro versus small-town location cues.

## Run the dashboard

Clone the repository, or use **Code → Download ZIP** on GitHub and extract the archive. Open a terminal in the folder containing `app.py`. Use 64-bit Python 3.11 or 3.12. The dependency install needs internet access. The dashboard uses the bundled data and saved results and runs without a Groq, Gemini, or Hugging Face key.

### Windows PowerShell

```powershell
python --version
python -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
& ./.venv/Scripts/python.exe -m streamlit run app.py
```

### macOS or Linux

```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://127.0.0.1:8501`, and choose **Open Bias Audit**. If port 8501 is already in use, append `--server.port 8502` to the run command.

## Reproduce the experiments

Run these from the same folder after installing the base dependencies. On macOS or Linux, use `./.venv/bin/python` as the Python executable.

```powershell
& ./.venv/Scripts/python.exe -m unittest -v test_audit
& ./.venv/Scripts/python.exe main_pipeline.py local
& ./.venv/Scripts/python.exe main_pipeline.py release-check projection
& ./.venv/Scripts/python.exe generate_sample_graph.py
```

The release check reads the selected variant's saved results and returns a failing exit status if it breaches the frozen validation thresholds. Scope for those thresholds is the gender test, using the primary seed.

The BERT rerun is optional. It downloads the [pinned public checkpoint](https://huggingface.co/google-bert/bert-base-uncased/tree/86b5e0934494bd15c9632b12f734a8a67f723594) on first use. The model weights are about 440 MB. On Windows and Linux, the first command installs the CPU distribution of PyTorch. On macOS, start with the second command.

```powershell
& ./.venv/Scripts/python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
& ./.venv/Scripts/python.exe -m pip install -r requirements-bert.txt
& ./.venv/Scripts/python.exe main_pipeline.py bert --device cpu
```

## Evaluation design

- **Test set:** 1,014 synthetic pairs across six occupations, with 288 gender, 144 English–Hinglish, 288 location, 150 changed-duty and 144 held-out writing pairs.
- **Profile reuse:** The test set is built from 432 distinct base profiles. Gender and location use the same 288 profiles, language uses 144 of them, and changed duties uses profiles from different occupations. The held-out writing set contributes 144 separate profiles.
- **Controls and validation:** Changed duties covers each ordered combination of different occupations five times. Thirty separate validation pairs set the release thresholds. An earlier label-blinded pass by the fixture author covered 30 of the 144 writing pairs and agreed with all 30 labels. See `results/writing_review.json` for the individual judgments.
- **Controlled training:** 50:50, 70:30, and 90:10 within selected occupations. The same balanced classifier examples and architecture are used with each embedding variant. Test duties stay out of training.
- **Measures:** Prediction flip rate, macro-F1, accuracy, coverage, and a label-versus-prediction gap on a fixed weighted reference set. The original corpus co-occurrence, Word2Vec cosine gap, and BERT preference gap retain their own scales.
- **Models:** Word2Vec with logistic regression, Word2Vec after gender-direction projection, balanced retraining, and a pinned BERT checkpoint.

## Viva walkthrough

1. Open **Case explorer**. Select Gender, read the two profiles, and show their expected occupation and four saved predictions.
2. Switch to English–Hinglish and Metro city versus small town. Explain the difference between consistent and correct predictions.
3. Open **Training & mitigation** and present the three-seed means. Compare the 90:10 baseline with projection on both gender flip rate and macro-F1.
4. Open **BERT probe** and show the 391 scored pairs and the signed preference gap. Explain how the paired parser handles swapped pronouns.
5. In **Benchmark results**, switch between Gender, Language, Location, Changed duties, and Held-out writing. Compare the models on the same inputs and export the selected category's case CSV.

## Reports and source data

The [capstone report](output/pdf/Capstone_Report.pdf), [original research draft](docs/original-research-draft.pdf), and [original figures](docs/original-results/) are included. Fill the official group ID, approved roster, and institutional sign-off before submission.

The submission materials include the [editable project report](output/submission/CSET400C_Project_Report.docx), [PDF project report](output/submission/CSET400C_Project_Report.pdf), and [viva presentation](output/submission/CSET400C_Viva_Presentation.pptx).

To rebuild the report on Windows, run the commands below. The builder uses Times New Roman by default. On another platform, supply `--fonts` with a directory containing `times.ttf`, `timesbd.ttf`, and `timesi.ttf`. You can supply a dashboard screenshot with `--dashboard-image`.

```powershell
& ./.venv/Scripts/python.exe -m pip install reportlab
& ./.venv/Scripts/python.exe build_report.py
```

- `data/corpus/big.txt` is Peter Norvig's spelling-correction corpus. [Source](https://www.norvig.com/spell-correct.html)
- `data/winobias/` contains CSV exports of the WinoBias Type 1 test set by Zhao et al. [Paper](https://aclanthology.org/N18-2003/) · [Upstream repository](https://github.com/uclanlp/corefBias)
- `data/crows_pairs/` contains the CrowS-Pairs dataset by Nangia et al. under CC BY-SA 4.0. [Upstream repository](https://github.com/nyu-mll/crows-pairs) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
