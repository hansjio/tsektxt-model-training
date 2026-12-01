<#
.SYNOPSIS
One-command pipeline from AI label CSVs (and optional human exports) to Taglish evaluation,
bootstrap CIs, McNemar tests, predictor ranking, scorecard, figures, and SUMMARY.md.

.NOTES
Labels are AI-generated from opened evidence URLs and exact quotes.
Reuses existing scripts in src/, predictors/, and scorecard/ without modifying them.
#>
[CmdletBinding()]
param(
    [string]$OutDir = ".tmp/taglish_run",
    [string]$Python = "E:\repos\tsektxt-app\.venv\Scripts\python.exe",
    [string[]]$AiCsvs = @(),
    [string]$BatchCsv = "",
    [string]$RemovalsCsv = "",
    [string]$ImportCsv = "",
    [string[]]$HumanCsvs = @(),
    [int]$Resamples = 2000,
    [int]$NPerm = 1000,
    [int]$NBoot = 500,
    [int]$NRepeats = 20,
    [switch]$PreliminaryRehearsal
)

$ErrorActionPreference = "Stop"
$env:CUDA_VISIBLE_DEVICES = ""

$RepoRoot = Split-Path -Parent $PSScriptRoot
$MainDataRoot = "E:\repos\tsektxt-model-training\data"

function Resolve-ExistingPath {
    param([string[]]$Candidates, [string]$Label)
    foreach ($c in $Candidates) {
        if ($c -and (Test-Path $c)) {
            return (Resolve-Path $c).Path
        }
    }
    throw "Could not find $Label in any candidate path: $($Candidates -join ', ')"
}

function Invoke-Py {
    param([string[]]$PyArgs, [string]$StepName)
    Write-Host "`n=== $StepName ===" -ForegroundColor Cyan
    & $Python @PyArgs
    if ($LASTEXITCODE -ne 0) {
        throw "$StepName failed with exit code $LASTEXITCODE"
    }
}

$sw = [System.Diagnostics.Stopwatch]::StartNew()

if (-not (Test-Path $Python)) {
    throw "Python executable not found: $Python"
}

if (-not $AiCsvs -or $AiCsvs.Count -eq 0) {
    $AiCsvs = @(
        (Resolve-ExistingPath @(
            (Join-Path $RepoRoot "data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_1_110.csv"),
            (Join-Path $MainDataRoot "external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_1_110.csv")
        ) "ai_suggested_1_110.csv"),
        (Resolve-ExistingPath @(
            (Join-Path $RepoRoot "data\external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_111_220.csv"),
            (Join-Path $MainDataRoot "external\labeling\ai_internal_DO_NOT_SHARE\ai_suggested_111_220.csv")
        ) "ai_suggested_111_220.csv")
    )
}

if (-not $BatchCsv) {
    $BatchCsv = Resolve-ExistingPath @(
        (Join-Path $RepoRoot "data\external\labeling\batch.csv"),
        (Join-Path $MainDataRoot "external\labeling\batch.csv")
    ) "batch.csv"
}

if (-not $RemovalsCsv) {
    $candRem = Join-Path (Split-Path -Parent $BatchCsv) "text_removals.csv"
    if (Test-Path $candRem) { $RemovalsCsv = $candRem }
}

if (-not $ImportCsv) {
    $ImportCsv = Resolve-ExistingPath @(
        (Join-Path $RepoRoot "data\external\annotation_tab_import.csv"),
        (Join-Path $MainDataRoot "external\annotation_tab_import.csv")
    ) "annotation_tab_import.csv"
}

$SplitsDir = Resolve-ExistingPath @(
    (Join-Path $RepoRoot "data\processed"),
    (Join-Path $MainDataRoot "processed")
) "data/processed"

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$OutDirAbs = (Resolve-Path $OutDir).Path
$TestCsv = Join-Path $OutDirAbs "taglish_test.csv"
$ConfigPath = Join-Path $RepoRoot "configs\config.yaml"

Push-Location $RepoRoot
try {
    # 1. Build test set + agreement.json + print class counts & T03 guard first
    $step1Args = @("labeling/ai_labels_to_testset.py", "--ai") + $AiCsvs + @(
        "--batch", $BatchCsv,
        "--import-csv", $ImportCsv,
        "--out", $TestCsv,
        "--agreement-out", (Join-Path $OutDirAbs "agreement.json")
    )
    if ($RemovalsCsv) {
        $step1Args += @("--removals", $RemovalsCsv)
    }
    if ($HumanCsvs -and $HumanCsvs.Count -gt 0) {
        $step1Args += @("--human") + $HumanCsvs
    }
    if ($PreliminaryRehearsal) {
        $step1Args += "--preliminary-rehearsal"
    }
    Invoke-Py $step1Args "1. Build Taglish test set & check T03 guard"

    # 2. Evaluate the 3 transformer models on CPU
    foreach ($model in @("roberta-tagalog", "mbert", "xlmr")) {
        Invoke-Py @(
            "src/evaluate_external.py",
            "--model", $model,
            "--csv", $TestCsv,
            "--out-dir", $OutDirAbs,
            "--config", $ConfigPath
        ) "2. Evaluate $model on Taglish test set"
    }

    # 3. Run TF-IDF baseline in an isolated temp dir (avoids touching repo results/ or models/)
    Invoke-Py @(
        "pipeline/postprocess.py", "baseline",
        "--repo-root", $RepoRoot,
        "--config", $ConfigPath,
        "--splits-dir", $SplitsDir,
        "--external", $TestCsv,
        "--out-dir", $OutDirAbs
    ) "3. Evaluate TF-IDF baseline on Taglish test set"

    # 4. Paired bootstrap CIs and Holm-McNemar tests
    Invoke-Py @(
        "src/external_stats.py",
        "--results-dir", $OutDirAbs,
        "--resamples", "$Resamples"
    ) "4. Bootstrap CIs & McNemar-Holm tests"

    # 5. Length bins breakdown
    Invoke-Py @(
        "src/length_bins.py",
        "--csv", $TestCsv,
        "--results", $OutDirAbs
    ) "5. Taglish accuracy by post length"

    # 6. Confidence check (temporarily stage calibration.json if present in repo results/)
    $repoCal = Join-Path $RepoRoot "results\calibration.json"
    $outCal = Join-Path $OutDirAbs "calibration.json"
    $copiedCal = $false
    if ((Test-Path $repoCal) -and -not (Test-Path $outCal)) {
        Copy-Item $repoCal $outCal
        $copiedCal = $true
    }
    try {
        Invoke-Py @(
            "src/confidence_check.py",
            "--file", "external_predictions.csv",
            "--results", $OutDirAbs
        ) "6. Confidence check (wrong vs right)"
    } finally {
        if ($copiedCal -and (Test-Path $outCal)) {
            Remove-Item $outCal -Force
        }
    }

    # 7. Figures (Taglish metrics, length bins, confidence)
    Invoke-Py @(
        "src/make_figures.py",
        "--results", $OutDirAbs
    ) "7. Generate Taglish figures"

    # 8. Comparison markdown via src/compare.py in isolated temp dir
    Invoke-Py @(
        "pipeline/postprocess.py", "compare",
        "--repo-root", $RepoRoot,
        "--out-dir", $OutDirAbs
    ) "8. Build comparison.md"

    # 9. Predictor ranking with the 3 transformer predictions
    $predOutDir = Join-Path $OutDirAbs "predictors"
    Invoke-Py @(
        "predictors/rank_predictors.py",
        "--features-csv", $ImportCsv,
        "--labels", $TestCsv,
        "--model-pred", "roberta-tagalog=$(Join-Path $OutDirAbs 'roberta-tagalog\external_predictions.csv')",
        "--model-pred", "mbert=$(Join-Path $OutDirAbs 'mbert\external_predictions.csv')",
        "--model-pred", "xlmr=$(Join-Path $OutDirAbs 'xlmr\external_predictions.csv')",
        "--out-dir", $predOutDir,
        "--n-perm", "$NPerm",
        "--n-boot", "$NBoot",
        "--n-repeats", "$NRepeats"
    ) "9. Run predictor ranking"

    # 10. Merged scorecard
    $scorecardIn = Join-Path $RepoRoot "results\scorecard"
    $scorecardOut = Join-Path $OutDirAbs "scorecard"
    Invoke-Py @(
        "scorecard/build_scorecard.py",
        "--in-dir", $scorecardIn,
        "--out-dir", $scorecardOut,
        "--human-ranking", (Join-Path $predOutDir "ranking.json")
    ) "10. Build merged scorecard"

    $sw.Stop()
    $elapsed = [math]::Round($sw.Elapsed.TotalSeconds, 2)

    # 11. Stamp every output and write SUMMARY.md
    $finArgs = @(
        "pipeline/postprocess.py", "finalize",
        "--out-dir", $OutDirAbs,
        "--runtime-seconds", "$elapsed",
        "--resamples", "$Resamples",
        "--n-perm", "$NPerm",
        "--n-boot", "$NBoot"
    )
    if ($PreliminaryRehearsal) {
        $finArgs += "--preliminary-rehearsal"
    }
    Invoke-Py $finArgs "11. Stamp outputs and write SUMMARY.md"

    Write-Host "`nDone in ${elapsed}s. Outputs in: $OutDirAbs" -ForegroundColor Green
} finally {
    Pop-Location
}
