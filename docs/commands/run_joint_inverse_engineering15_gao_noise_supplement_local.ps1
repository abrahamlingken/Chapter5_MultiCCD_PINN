param(
    [string]$PythonExe = "D:\anaconda3\envs\radiative-transport-pinns\python.exe",
    [string]$CaseName = "TH_A_PureAbsorption",
    [string]$Quality = "joint_v67_formal_grid12_ccd30_i4x64_forwardpinn",
    [string]$ReferenceName = "REF_FORWARD_PINN_DATASET",
    [string]$ForwardRun = "Results/Chapter5_Forward_Formal/TH_A_PureAbsorption/formal_fixbc2_v67_v63_nboundary2x_local/seed_000",
    [string]$ResultsRoot = "Results/Chapter5_Inverse_Engineering15_GaoNoiseSupplement",
    [int]$NoiseSeed = 123,
    [switch]$Force
)

$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent (Split-Path -Parent $PSScriptRoot))
New-Item -ItemType Directory -Force -Path "docs/logs" | Out-Null

$configs = @(
    @{
        Label = "eng15_ccd2581114"
        Display = "CCD(2)(5)(8)(11)(14), no z=0"
        Preset = "GI_ENGINEERING15_CCD2581114_30x30_FOV120_BOUNDARY"
    },
    @{
        Label = "eng15_all15"
        Display = "15 CCDs, no z=0"
        Preset = "GI_ENGINEERING15_ALL15_30x30_FOV120_BOUNDARY"
    }
)

$noiseLevels = @(
    @{ Value = 0; Label = "noise00" },
    @{ Value = 5; Label = "noise05" },
    @{ Value = 10; Label = "noise10" },
    @{ Value = 15; Label = "noise15" },
    @{ Value = 20; Label = "noise20" }
)

$seedIndices = @(0, 1, 2)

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

Write-Host "[start] Engineering 15CCD Gao-style noise supplement"
Write-Host "[config] quality=$Quality reference=$ReferenceName noise_model=gao_multiplicative noise_seed=$NoiseSeed"
Write-Host "[config] forward_run=$ForwardRun"
Write-Host "[config] noise levels: 0%, 5%, 10%, 15%, 20%; train seeds: 0, 1, 2"

& $PythonExe -m py_compile `
    Current/Configs/detector_presets.py `
    Current/Configs/inverse_quality.py `
    Current/Training/train_3d_thermal_inverse_joint.py `
    Current/Evaluation/generate_ccd_synthetic_dataset.py `
    Current/Utils/inverse_measurement_io.py
if ($LASTEXITCODE -ne 0) {
    throw "py_compile failed"
}

if (-not (Test-Path $ForwardRun)) {
    throw "Forward PINN run directory not found: $ForwardRun"
}

foreach ($config in $configs) {
    $preset = [string]$config.Preset
    $label = [string]$config.Label
    Write-Host "[prepare] $($config.Display): $preset"

    Invoke-LoggedProcess `
        -LogPath "docs/logs/engineering15_prepare_forwardpinn_${label}_gao_noise.log" `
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

    foreach ($noise in $noiseLevels) {
        $noiseValue = [string]$noise.Value
        $noiseLabel = [string]$noise.Label
        foreach ($seed in $seedIndices) {
            $runName = "joint_v67_i4x64_grid12_forwardpinn_engineering15_${label}_${noiseLabel}_gao"
            $summaryPath = Join-Path $ResultsRoot "$CaseName/$runName/$(Format-SeedDir -Seed $seed)/joint_inverse_summary.json"
            if ((-not $Force) -and (Test-Path $summaryPath)) {
                Write-Host "[skip] $runName seed=$seed already completed"
                continue
            }

            $logPath = "docs/logs/${runName}_seed{0:D3}.log" -f $seed
            Write-Host "[run] $runName seed=$seed gao_noise=${noiseValue}% noise_seed=$NoiseSeed"
            Invoke-LoggedProcess `
                -LogPath $logPath `
                -Command @(
                    $PythonExe, "-m", "Current.Training.train_3d_thermal_inverse_joint",
                    "--case", $CaseName,
                    "--quality", $Quality,
                    "--detector-preset", $preset,
                    "--reference-name", $ReferenceName,
                    "--noise-level", $noiseValue,
                    "--noise-model", "gao_multiplicative",
                    "--noise-seed", ([string]$NoiseSeed),
                    "--results-root", $ResultsRoot,
                    "--run-name", $runName,
                    "--seed-index", ([string]$seed),
                    "--execute-training"
                )
        }
    }
}

Write-Host "[done] Engineering 15CCD Gao-style noise supplement completed."
