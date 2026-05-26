param(
    [string]$PythonExe = "D:\anaconda3\envs\radiative-transport-pinns\python.exe",
    [string]$CaseName = "TH_A_PureAbsorption",
    [string]$ReferenceName = "REF_FORWARD_PINN_DATASET",
    [string]$ForwardRun = "Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v67_v63_nboundary2x_local/seed_000",
    [string]$ResultsRoot = "Results/Chapter5_Inverse_Engineering15_All15_AntiRegularizationPressure",
    [double]$LambdaMeasurement = 20.0,
    [double]$NoiseLevel = 80.0,
    [int]$NoiseSeed = 123,
    [int]$SeedIndex = 0,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
New-Item -ItemType Directory -Force -Path "docs/logs" | Out-Null

$label = "eng15_all15"
$preset = "GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY"

$experiments = @(
    @{
        Label = "no_phys_i4x64"
        Quality = "joint_v67_formal_grid12_ccd30_i4x64_forwardpinn"
        LambdaPde = 0.0
        LambdaBc = 0.0
        LambdaINeg = 0.0
        NColl = 128
        NBoundary = 96
        AdamIters = 1600
        LbfgsMaxIter = 5000
        Description = "Measurement-only inverse using the current 4x64 I-network."
    },
    @{
        Label = "no_phys_i8x128"
        Quality = "joint_v67_formal_grid12_ccd30_selected"
        LambdaPde = 0.0
        LambdaBc = 0.0
        LambdaINeg = 0.0
        NColl = 128
        NBoundary = 96
        AdamIters = 1600
        LbfgsMaxIter = 5000
        Description = "Measurement-only inverse using the larger 8x128 I-network."
    },
    @{
        Label = "pde_only_i4x64"
        Quality = "joint_v67_formal_grid12_ccd30_i4x64_forwardpinn"
        LambdaPde = 0.25
        LambdaBc = 0.0
        LambdaINeg = 0.0
        NColl = 14336
        NBoundary = 96
        AdamIters = 1200
        LbfgsMaxIter = 4000
        Description = "Boundary loss removed; PDE regularization retained."
    },
    @{
        Label = "bc_only_i4x64"
        Quality = "joint_v67_formal_grid12_ccd30_i4x64_forwardpinn"
        LambdaPde = 0.0
        LambdaBc = 0.5
        LambdaINeg = 0.0
        NColl = 128
        NBoundary = 26624
        AdamIters = 1200
        LbfgsMaxIter = 4000
        Description = "PDE loss removed; zero-inflow boundary regularization retained."
    },
    @{
        Label = "lmea1e4_fullphys_i4x64"
        Quality = "joint_v67_formal_grid12_ccd30_i4x64_forwardpinn"
        LambdaMeasurementOverride = 10000.0
        LambdaPde = 0.25
        LambdaBc = 0.5
        LambdaINeg = 0.05
        NColl = 14336
        NBoundary = 26624
        AdamIters = 1200
        LbfgsMaxIter = 4000
        Description = "Extreme measurement weight with the original full physics constraints."
    }
)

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
$noiseLabel = Format-NoiseLabel -Value $NoiseLevel
Write-Host "[start] Engineering 15CCD anti-regularization pressure experiments"
Write-Host "[config] detector=$preset reference=$ReferenceName noise_model=gao_multiplicative"
Write-Host "[config] lambda_measurement_default=$LambdaMeasurement noise=${NoiseLevel}% noise_seed=$NoiseSeed seed_index=$SeedIndex"
Write-Host "[config] results_root=$ResultsRoot"
Write-Host "[config] started=$($started.ToString('yyyy-MM-dd HH:mm:ss'))"

& $PythonExe -m py_compile `
    Current/Configs/detector_presets.py `
    Current/Configs/inverse_quality.py `
    Current/EquationModels/RadTrans3D_ThermalInverseJoint.py `
    Current/Models/joint_inverse_fields.py `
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

Write-Host "[prepare] Engineering 15CCD forward-PINN detector dataset"
Invoke-LoggedProcess `
    -LogPath "docs/logs/engineering15_prepare_forwardpinn_${label}_anti_regularization_pressure.log" `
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

foreach ($experiment in $experiments) {
    $lambdaThis = $LambdaMeasurement
    if ($experiment.ContainsKey("LambdaMeasurementOverride")) {
        $lambdaThis = [double]$experiment.LambdaMeasurementOverride
    }
    $lambdaLabel = Format-LambdaLabel -Value $lambdaThis
    $runName = "joint_v67_anti_${label}_$($experiment.Label)_${lambdaLabel}_${noiseLabel}_gao"
    $summaryPath = Join-Path $ResultsRoot "$CaseName/$runName/$(Format-SeedDir -Seed $SeedIndex)/joint_inverse_summary.json"
    if ((-not $Force) -and (Test-Path $summaryPath)) {
        Write-Host "[skip] $runName seed=$SeedIndex already completed"
        continue
    }

    $logPath = "docs/logs/${runName}_seed{0:D3}.log" -f $SeedIndex
    Write-Host "[run] $runName"
    Write-Host "[run] $($experiment.Description)"
    Write-Host "[run] quality=$($experiment.Quality) lambda_measurement=$lambdaThis lambda_pde=$($experiment.LambdaPde) lambda_bc=$($experiment.LambdaBc) lambda_i_negative=$($experiment.LambdaINeg) n_coll=$($experiment.NColl) n_boundary=$($experiment.NBoundary)"
    Invoke-LoggedProcess `
        -LogPath $logPath `
        -Command @(
            $PythonExe, "-m", "Current.Training.train_3d_thermal_inverse_joint",
            "--case", $CaseName,
            "--quality", ([string]$experiment.Quality),
            "--detector-preset", $preset,
            "--reference-name", $ReferenceName,
            "--noise-level", ([string]$NoiseLevel),
            "--noise-model", "gao_multiplicative",
            "--noise-seed", ([string]$NoiseSeed),
            "--results-root", $ResultsRoot,
            "--run-name", $runName,
            "--seed-index", ([string]$SeedIndex),
            "--lambda-measurement", ([string]$lambdaThis),
            "--lambda-pde", ([string]$experiment.LambdaPde),
            "--lambda-bc", ([string]$experiment.LambdaBc),
            "--lambda-i-negative", ([string]$experiment.LambdaINeg),
            "--n-coll", ([string]$experiment.NColl),
            "--n-boundary", ([string]$experiment.NBoundary),
            "--adam-iters", ([string]$experiment.AdamIters),
            "--lbfgs-max-iter", ([string]$experiment.LbfgsMaxIter),
            "--execute-training"
        )
}

$finished = Get-Date
$elapsed = $finished - $started
Write-Host "[done] Engineering 15CCD anti-regularization pressure experiments completed."
Write-Host "[done] finished=$($finished.ToString('yyyy-MM-dd HH:mm:ss')) elapsed=$($elapsed.ToString())"
