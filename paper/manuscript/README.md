# Building the paper

The submitted draft in this local package is [PAPER.pdf](../PAPER.pdf). Its editable source is [PAPER.md](../PAPER.md). The original manuscript revision is d71ba6b. Figure and table numbers refer to that version. For the top-level numerical audit see the [release instructions](../../README.md).

## Check the tables

From the repository root with the project environment active, run

~~~sh
python paper/manuscript/check_tables.py
~~~

The checker compares table values with archived development CSVs, the held-out summary and the empirical development intervals. It does not generate new predictions.

## Optional rebuild

Run this in a disposable copy because the original typesetter replaces the existing PDF and illustrations. The typesetter uses Windows Georgia and Calibri fonts. The rebuild is separate from verification and is unnecessary for using the release. In PowerShell, from the repository root and with the environment active, run

~~~powershell
python -m pip install reportlab==5.2.0
$env:TEACH_CONFIG = (Resolve-Path source/teacher.json).Path
$env:PYTHONPATH = (Resolve-Path source).Path
Push-Location paper
try {
  python -m manuscript.figures
  python -m manuscript.design
  python manuscript/intervals.py
  python manuscript/check_tables.py
  python manuscript/build.py
} finally {
  Pop-Location
  Remove-Item Env:TEACH_CONFIG
  Remove-Item Env:PYTHONPATH
}
~~~

The figures use archived scores and deterministic development views. The generator uses the original project code under source/teach. Pages are separated by explicit markers in Markdown. Inspect page breaks and math after changes. Generated artifacts can differ across environments. Use an unmodified copy for checksum verification.
