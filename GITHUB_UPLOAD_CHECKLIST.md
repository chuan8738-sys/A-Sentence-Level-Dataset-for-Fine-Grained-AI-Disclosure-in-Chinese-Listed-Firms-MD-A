# GitHub Upload Checklist

## Short Answer

Yes. You should upload the **contents inside** this folder as the repository root:

`D:\05-AI washing\github_public_release_ai_disclosure_dataset_20260404_201855`

In other words:

- upload `README.md`, `data/`, `code/`, `prompts/`, `figures/`, `paper/`, and the other root files
- do **not** upload the outer folder itself as an extra nested directory unless you want the repository to contain one more unnecessary top-level folder

## Recommended Repository Root Structure

Your GitHub repository root should look like this:

```text
README.md
CITATION.cff
DATASET_CARD.md
LICENSE_DECISION_REQUIRED.md
.gitignore
GITHUB_UPLOAD_CHECKLIST.md
code/
data/
figures/
paper/
prompts/
```

## Before Uploading

Please check these items first:

1. Confirm that releasing the derived data files is consistent with your source-data permissions.
2. Decide the final license.
3. Update `CITATION.cff` with final author and version information.
4. Decide whether to keep both paper files in `paper/`, or keep only the ASCII-name version:
   `paper/DSAA_2026_manuscript_word_friendly.md`
5. Confirm that you do not want to upload raw text, full context text, logs, or intermediate pipeline folders.

## Easiest Upload Method: GitHub Web Upload

If you do not have Git installed locally, this is the easiest method.

### Step 1

Create a new empty repository on GitHub.

Suggested repository name:

`ai-disclosure-sentence-level-dataset`

### Step 2

Do **not** initialize the new repository with extra files if you want the cleanest upload flow.

That means:

- no auto-generated `README`
- no `.gitignore`
- no license template

because these files already exist in your local release folder.

### Step 3

Open the new repository page and choose:

`uploading an existing file`

or drag files directly into the repository page.

### Step 4

Open this folder locally:

`D:\05-AI washing\github_public_release_ai_disclosure_dataset_20260404_201855`

Then select **all files and folders inside it** and drag them into GitHub.

Upload these items directly:

- `README.md`
- `CITATION.cff`
- `DATASET_CARD.md`
- `LICENSE_DECISION_REQUIRED.md`
- `.gitignore`
- `GITHUB_UPLOAD_CHECKLIST.md`
- `code/`
- `data/`
- `figures/`
- `paper/`
- `prompts/`

Do **not** drag the outer folder itself if GitHub would preserve it as one extra wrapper directory.

### Step 5

Commit the upload with a message such as:

`Initial public release package`

## Better Long-Term Method: Upload After Installing Git

If you later install Git on this machine, use:

`init_git_repository_when_git_is_available.ps1`

inside the release folder.

That will initialize the repository locally, after which you can:

1. `git add .`
2. `git commit -m "Initial public release package"`
3. connect to the remote GitHub repository
4. `git push -u origin main`

## Files You Should Upload

### Root files

- `README.md`
- `CITATION.cff`
- `DATASET_CARD.md`
- `LICENSE_DECISION_REQUIRED.md`
- `.gitignore`
- `GITHUB_UPLOAD_CHECKLIST.md`

### Data files

- `data/sentence_labels_public.csv`
- `data/firm_year_metrics.csv`
- `data/year_level_action_shares.csv`
- `data/run_summary.json`
- `data/input_with_context_summary.json`
- `data/plus_review_candidates_summary.json`
- `data/schema.md`
- `data/label_schema.md`
- `data/dataset_release_summary.json`

### Code and prompts

- `code/run_qwen_v2_3_full.py`
- `prompts/System Prompt_v2_4.txt`
- `prompts/User Prompt_v2_4.txt`

### Figures

- `figures/DSAA_2026_Figure1.drawio`
- `figures/DSAA_2026_Figure2.drawio`
- `figures/DSAA_2026_Table1.drawio`
- `figures/DSAA_2026_Table2.drawio`
- `figures/DSAA_2026_Table3.drawio`

### Paper draft

- `paper/DSAA_2026_manuscript_word_friendly.md`

Optional:

- `paper/DSAA_2026_英文主稿_Word版_docx友好结构稿.md`

## Files You Should Not Upload

Do not upload the full private working directory or the large intermediate files outside this release folder, especially:

- raw sentence tables
- full-context CSV files
- model raw outputs
- logs
- retry manifests
- temporary split files
- pipeline stage folders

## Final Check After Upload

After the upload is complete, confirm that:

1. `README.md` renders correctly on the repository front page.
2. `CITATION.cff` is visible at the repository root.
3. The `data/` folder opens normally and the CSV files are present.
4. The repository root is clean and does not contain an unnecessary wrapper folder.
5. No private or oversized raw data files were accidentally uploaded.
