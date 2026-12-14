# Launch UnrealEditor 5.8 on the shared AirTraffic project, run s9_ue_fps_inside_editor.py, never save.
# Usage: powershell -File s9_run_ue.ps1 [-Smoke]
param([switch]$Smoke)
$ue = "D:\Epic Games\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe"
$proj = "D:\Deep-AeroTwin-UE57-Test\Unreal\AirTraffic.uproject"
$script = Join-Path $PSScriptRoot "s9_ue_fps_inside_editor.py"
$env:PB_EVID_OUT = "D:\UPNA\papers\vrih_pipeline_b\local_data\evidence_20261028\ue"
if ($Smoke) { $env:PB_EVID_SMOKE = "1" } else { $env:PB_EVID_SMOKE = "0" }
New-Item -ItemType Directory -Force $env:PB_EVID_OUT | Out-Null
# -ExecutePythonScript quits the editor right after the script returns (Cmd: QUIT_EDITOR seen in the log),
# so the script is started with the 'py' console command instead.
$args = @($proj, "-ExecCmds=`"py $script`"", "-nosplash", "-NoSound", "-log", "-unattended", "-ResX=1920", "-ResY=1080",
          "-ini:EditorPerProjectUserSettings:[/Script/UnrealEd.EditorLoadingSavingSettings]:bAutoSaveEnable=False",
          "-ini:EditorPerProjectUserSettings:[/Script/UnrealEd.EditorPerformanceSettings]:bThrottleCPUWhenNotForeground=False")
$p = Start-Process -FilePath $ue -ArgumentList $args -PassThru
"started pid $($p.Id)"
$p.WaitForExit(5400000) | Out-Null
"exit code $($p.ExitCode)"
