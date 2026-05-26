param(
    [string]$PythonExe = "D:\anaconda3\envs\radiative-transport-pinns\python.exe",
    [string]$CaseName = "TH_A_PureAbsorption",
    [string]$Quality = "joint_v67_formal_grid12_ccd30_i4x64_forwardpinn",
    [string]$ReferenceName = "REF_FORWARD_PINN_DATASET",
    [string]$ForwardRun = "Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v67_v63_nboundary2x_local/seed_000",
    [string]$ResultsRoot = "Results/Chapter5_Inverse_Engineering15_All15_PhysicsSamplingAblation",
    [double]$LambdaMeasurement = 20.0,
    [double]$NoiseLevel = 80.0,
    [int]$NoiseSeed = 123,
    [int]$SeedIndex = 0,
    [switch]$IncludeCurrent,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
New-Item -ItemType Directory -Force -Path "docs/logs" | Out-Null

$label = "eng15_all15"
$display = "15 CCDs, no z=0"
$preset = "GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY"
$currentNColl = 14336
$currentNBoundary = 26624

$samplingLevels = @()
if ($IncludeCurrent) {
    $samplingLevels += @{
        Label = "phys100"
        Fraction = 1.0
        NColl = $currentNColl
        NBoundary = $currentNBoundary
    }
}
$samplingLevels += @{
    Label = "phys067"
    Fraction = 2.0 / 3.0
    NColl = [int][Math]::Round($currentNColl * 2.0 / 3.0)
    NBoundary = [int][Math]::Round($currentNBoundary * 2.0 / 3.0)
}
$samplingLevels += @{
    Label = "phys033"
    Fraction = 1.0 / 3.0
    NColl = [int][Math]::Round($currentNColl / 3.0)
    NBoundary = [int][Math]::Round($currentNBoundary / 3.0)
}
$samplingLevels += @{
    Label = "phys017"
    Fraction = 1.0 / 6.0
    NColl = [int][Math]::Round($currentNColl / 6.0)
    NBoundary = [int][Math]::Round($currentNBoundary / 6.0)
}

function Invoke-LoggedProcess {
    param(
        [Parameter(Mandatory = $true)]
        [string]$LogPath,
        [Parameter(Mandatory = $true)]
        [string[]]$Command
    )

    $logDir = Split-Path -Parent $LogPath
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null
    $logFullPath = Join-Path (Resolve-Path -LiteralPath $logDir).Path (Split-Path -Leaf $LogPath)
    $errPath = "${logFullPath}.stderr"
    if (Test-Path $logFullPath) { Remove-Item -LiteralPath $logFullPath -Force }
    if (Test-Path $errPath) { Remove-Item -LiteralPath $errPath -Force }

    $process = Start-Process `
        -FilePath $Command[0] `
        -ArgumentList $Command[1..($Command.Length - 1)] `
        -RedirectStandardOutput $logFullPath `
        -RedirectStandardError $errPath `
        -WindowStyle Hidden `
        -Wait `
        -PassThru

    if (Test-Path $errPath) {
        $stderrText = Get-Content -LiteralPath $errPath -Raw -ErrorAction SilentlyContinue
        if (-not [string]::IsNullOrWhiteSpace($stderrText)) {
            Add-Content -LiteralPath $logFullPath -Value ""
            Add-Content -LiteralPath $logFullPath -Value "[stderr]"
            Add-Content -LiteralPath $logFullPath -Value $stderrText
        }
    }

    if ($process.ExitCode -ne 0) {
        throw "Command failed with exit code $($process.ExitCode). See $logFullPath and $errPath"
    }
}

function Format-SeedDir {
    param([int]$Seed)
    return ("seed_{0:D3}" -f $Seed)
}

function Format-NoiseLabel {
    param([double]$Value)
    return ("noise{0:D2}" -f [int][Math]::Round($Value))
}

function Format-LambdaLabel {
    param([double]$Value)
    if ([Math]::Abs($Value) -lt 1.0e-12) {
        return "lmea0"
    }
    $text = ("{0:g}" -f $Value).Replace("-", "m").Replace(".", "p")
    return "lmea$text"
}

$started = Get-Date
$lambdaLabel = Format-LambdaLabel -Value $LambdaMeasurement
$noiseLabel = Format-NoiseLabel -Value $NoiseLevel
Write-Host "[start] Engineering 15CCD physics-sampling ablation"
Write-Host "[config] quality=$Quality reference=$ReferenceName noise_model=gao_multiplicative"
Write-Host "[config] forward_run=$ForwardRun"
Write-Host "[config] detector=$display preset=$preset"
Write-Host "[config] lambda_measurement=$LambdaMeasurement noise=${NoiseLevel}% noise_seed=$NoiseSeed seed_index=$SeedIndex"
Write-Host "[config] current n_coll=$currentNColl n_boundary=$currentNBoundary"
Write-Host "[config] results_root=$ResultsRoot"
Write-Host "[config] started=$($started.ToString('yyyy-MM-dd HH:mm:ss'))"

& $PythonExe -m py_compile `
    Current/Configs/detector_presets.py `
    Current/Configs/inverse_quality.py `
    Current/Training/inverse_joint_helpers.py `
    Current/Training/train_3d_thermal_inverse_joint.py `
    Current/Evaluation/generate_ccd_synthetic_dataset.py `
    Current/Utils/inverse_measurement_io.py
if ($LASTEXITCODE -ne 0) {
    throw "py_compile failed"
}

if (-not (Test-Path $ForwardRun)) {
    throw "Forward PINN run directory not found: $ForwardRun"
}

Write-Host "[prepare] ${display}: $preset"
Invoke-LoggedProcess `
    -LogPath "docs/logs/engineering15_prepare_forwardpinn_${label}_physics_sampling_ablation.log" `
    -Command @(
        $PythonExe, "-m", "Current.Evaluation.generate_ccd_synthetic_dataset",
        "--observation-backend", "boundary_detector",
        "--detector-preset", $preset,
        "--case", $CaseName,
        "--model-path", $ForwardRun,
        "--model-load-preference", "state_dict",
        "--output-mode", "normalized_firstpass",
        "--contract-mode", "report_only",
        "--source-intensity-array", "raw",
        "--outdir", "Artifacts/CCD_Synthetic/$CaseName/$preset"
    )

foreach ($level in $samplingLevels) {
    $runName = "joint_v67_i4x64_grid12_forwardpinn_engineering15_${label}_${lambdaLabel}_${noiseLabel}_$($level.Label)_gao"
    $summaryPath = Join-Path $ResultsRoot "$CaseName/$runName/$(Format-SeedDir -Seed $SeedIndex)/joint_inverse_summary.json"
    if ((-not $Force) -and (Test-Path $summaryPath)) {
        Write-Host "[skip] $runName seed=$SeedIndex already completed"
        continue
    }

    $logPath = "docs/logs/${runName}_seed{0:D3}.log" -f $SeedIndex
    Write-Host "[run] $runName seed=$SeedIndex fraction=$($level.Fraction) n_coll=$($level.NColl) n_boundary=$($level.NBoundary)"
    Invoke-LoggedProcess `
        -LogPath $logPath `
        -Command @(
            $PythonExe, "-m", "Current.Training.train_3d_thermal_inverse_joint",
            "--case", $CaseName,
            "--quality", $Quality,
            "--detector-preset", $preset,
            "--reference-name", $ReferenceName,
            "--noise-level", ([string]$NoiseLevel),
            "--noise-model", "gao_multiplicative",
            "--noise-seed", ([string]$NoiseSeed),
            "--results-root", $ResultsRoot,
            "--run-name", $runName,
            "--seed-index", ([string]$SeedIndex),
            "--lambda-measurement", ([string]$LambdaMeasurement),
            "--n-coll", ([string]$level.NColl),
            "--n-boundary", ([string]$level.NBoundary),
            "--execute-training"
        )
}

$finished = Get-Date
$elapsed = $finished - $started
Write-Host "[done] Engineering 15CCD physics-sampling ablation completed."
Write-Host "[done] finished=$($finished.ToString('yyyy-MM-dd HH:mm:ss')) elapsed=$($elapsed.ToString())"
