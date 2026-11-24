param(
    [ValidatePattern('^[D-Zd-z]:$')]
    [string]$Drive = 'R:'
)

$ErrorActionPreference = 'Stop'
$driveRoot = "$Drive\"
if ([IO.DriveInfo]::GetDrives().Name -contains $driveRoot) {
    throw "$Drive is already in use. Choose an unused drive with -Drive."
}

subst.exe $Drive $PSScriptRoot
if ($LASTEXITCODE -ne 0) {
    throw "Could not map the build directory to $Drive."
}

$previousCore = $env:PLATFORMIO_CORE_DIR
$previousTelemetry = $env:PLATFORMIO_SETTING_ENABLE_TELEMETRY
try {
    $env:PLATFORMIO_CORE_DIR = Join-Path $driveRoot '.toolchain\pio'
    $env:PLATFORMIO_SETTING_ENABLE_TELEMETRY = 'no'
    $pio = Join-Path $driveRoot '.toolchain\bin\pio.exe'
    $project = Join-Path $driveRoot 'firmware\EmotiBit_ble_firmware'
    & $pio run -d $project -e featheresp32_ble
    $buildResult = $LASTEXITCODE
} finally {
    $env:PLATFORMIO_CORE_DIR = $previousCore
    $env:PLATFORMIO_SETTING_ENABLE_TELEMETRY = $previousTelemetry
    subst.exe $Drive /D
}

exit $buildResult
