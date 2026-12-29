# Run with Windows PowerShell 7 and the cached build Python. No package, signing or install operations.
param([string]$Operator=(Join-Path $PSScriptRoot '../deploy-ecs.ps1'),[string]$BuildPython='python.exe')
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
function Require([bool]$Ok,[string]$Message){if(!$Ok){throw $Message}}
function Reject([scriptblock]$Action,[string]$Pattern){
  $why='';try{& $Action | Out-Null}catch{$why=$_.Exception.Message}
  Require ($why -like $Pattern) "Expected '$Pattern', got '$why'"
}
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Operator,[ref]$null,[ref]$errors)
if($errors){throw ($errors|Out-String)}
foreach($fn in $ast.FindAll({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst]},$true)){
  . ([scriptblock]::Create($fn.Extent.Text))
}
foreach($options in @(@{},@{LocalOnly=$true},@{BuildMode='Prod'},@{BuildMode='Beta';LocalOnly=$true},
                       @{BuildMode='Prod';LocalOnly=$true;BuildOnly=$true},@{BuildMode='Prod';LocalOnly=$true;LocalSetup=$true})){
  Reject {& $Operator -LocalProfileBackup -WhatIf @options} '*LocalProfileBackup requires*'
}
$Repository=Split-Path -Parent (Split-Path -Parent ([IO.Path]::GetFullPath($Operator)))
$root=Join-Path ([IO.Path]::GetTempPath()) ('profile-backup-'+[Guid]::NewGuid().ToString('N'))
$null=New-Item -ItemType Directory -Path $root
$priorLocal=$env:LOCALAPPDATA
try {
  $env:LOCALAPPDATA=$root
  $expected=Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'SemantierAgent-ProfileBackups'
  Require ((Get-LocalProfileBackupRoot) -ceq $expected) 'An environment override redirected the backup root'
  $env:LOCALAPPDATA=$priorLocal
  # Replace only the OS known-folder boundary. Exercise real private creation, backup, SQLite and checkpoint I/O.
  function Get-LocalProfileBackupRoot {Join-Path $root 'SemantierAgent-ProfileBackups'}
  $LocalProfileBackup=$false
  $Output=Join-Path $root 'ecs-deploy-20261228-120000-0123abcd'
  $UserProfile=Join-Path $root 'profile'
  $BuildMode='Prod';$Version='0.0.223.0';$SourceCommit='a'*40
  $utf8=[Text.UTF8Encoding]::new($false)
  $script:statusClock=[Diagnostics.Stopwatch]::StartNew()
  $script:milestoneClock=[Diagnostics.Stopwatch]::StartNew()
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  $script:checkpoints=@{}
  Require ((Get-ProfileBackupPath $Output) -ceq (Join-Path $Output 'profile-backup')) 'Default backup changed'
  $versioned=Join-Path $root 'SemantierAgent-0.0.223.0'
  Require ((Get-ProfileBackupPath $versioned) -ceq (Join-Path $versioned 'records\profile-backup')) 'Versioned backup changed'
  $bindingFields=[ordered]@{mode=$BuildMode;source=$SourceCommit;version=$Version;profile=$UserProfile}
  Require ((Get-DeploymentBinding $Output) -ceq ($bindingFields | ConvertTo-Json -Compress)) 'Legacy binding changed'
  $LocalProfileBackup=$true
  $backup=Get-ProfileBackupPath $Output
  Require ($backup -ceq (Join-Path (Get-LocalProfileBackupRoot) (Split-Path -Leaf $Output))) 'Run name not isolated'
  Require (!(Test-Path -LiteralPath $backup)) 'Path selection changed disk'
  Reject {Get-ProfileBackupPath (Join-Path $root 'arbitrary')} '*run name*'
  Reject {$UserProfile=Get-LocalProfileBackupRoot;Get-ProfileBackupPath $Output} '*overlap*'
  Reject {$UserProfile=Join-Path $backup 'nested';Get-ProfileBackupPath $Output} '*overlap*'
  Reject {Get-ProfileBackupPath (Join-Path $UserProfile (Split-Path -Leaf $Output))} '*overlap*'
  $null=New-Item -Path $Output,$UserProfile -ItemType Directory
  $junction=Join-Path $root 'redirect'
  $null=New-Item -ItemType Junction -Path $junction -Target $UserProfile
  try {
    Reject {function Get-LocalProfileBackupRoot {$junction};Get-ProfileBackupPath $Output} '*reparse*'
  } finally {[IO.Directory]::Delete($junction)}
  $junction=Join-Path $UserProfile 'linked'
  $null=New-Item -ItemType Junction -Path $junction -Target $Output
  try {Reject {Assert-LocalProfileBackupCheckpoint $null} '*reparse*'} finally {[IO.Directory]::Delete($junction)}
  $profileFile=Join-Path $UserProfile 'model.dat'
  [IO.File]::WriteAllText($profileFile,'synthetic model')
  [IO.File]::WriteAllText((Join-Path $UserProfile 'gateway.pid'),'fixture')
  $db=Join-Path $UserProfile 'sessions.sqlite'
  & $BuildPython -I -B -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); c.executescript('CREATE TABLE sessions(id INTEGER); INSERT INTO sessions VALUES(42);'); c.close()" $db
  Require ($LASTEXITCODE -eq 0) 'SQLite fixture failed'
  $script:runBinding=Get-DeploymentBinding $Output
  $plan=[ordered]@{profileBackup=$backup;output=$Output;sourceCommit=$SourceCommit;version=$Version}
  $receipt=[ordered]@{plan=$plan;profileBackup=$backup}
  Assert-LocalProfileBackupCheckpoint $null
  New-LocalProfileBackup
  Reject {Assert-LocalProfileBackupCheckpoint $null} '*already exists*'
  $files=@(Save-ProfileBackup $backup)
  Require ($files.Count -eq 2 -and !(Test-Path -LiteralPath (Join-Path $backup 'gateway.pid'))) 'Profile coverage mismatch'
  [IO.File]::WriteAllText($profileFile,'changed')
  Require ([IO.File]::ReadAllText((Join-Path $backup 'model.dat')) -ceq 'synthetic model') 'Backup is not independent'
  Preserve-Databases 'verify'
  $saved=Read-RunCheckpoint $script:statusLog
  Require ($saved.stage -ceq 'backup' -and $saved.receipt.profileBackup -ceq $backup) 'Checkpoint path missing'
  $bound=$saved.binding | ConvertFrom-Json
  Require ($bound.source -ceq $SourceCommit -and $bound.version -ceq $Version -and $bound.profileBackup -ceq $backup -and $bound.output -ceq $Output) 'Backup binding incomplete'
  Assert-LocalProfileBackupCheckpoint $saved
  Require (@(Read-ProfileBackup $backup).Count -eq 2) 'Verified inventory did not resume'
  Reject {$script:runBinding=Get-DeploymentBinding (Join-Path $root 'ecs-deploy-20261228-120001-0123abcd');Assert-LocalProfileBackupCheckpoint $saved} '*binding*'
  $script:runBinding=Get-DeploymentBinding $Output
  $changed=$saved | ConvertTo-Json -Depth 12 | ConvertFrom-Json
  $changed.receipt.profileBackup=$UserProfile
  Reject {Assert-LocalProfileBackupCheckpoint $changed} '*binding*'
  foreach($field in @('sourceCommit','version','profileBackup','output')){
    $changed=$saved | ConvertTo-Json -Depth 12 | ConvertFrom-Json
    $changed.receipt.plan.$field='changed'
    Reject {Assert-LocalProfileBackupCheckpoint $changed} '*binding*'
  }
  # The live profile may have changed after a successful backup.
  $junction=Join-Path $UserProfile 'linked-after-backup'
  $null=New-Item -ItemType Junction -Path $junction -Target $Output
  try {
    Reject {Assert-LocalProfileBackupCheckpoint $saved} '*reparse*profile source*'
    Reject {Save-ProfileBackup $backup} '*reparse*profile source*'
    Reject {Preserve-Databases 'verify'} '*reparse*profile source*'
  } finally {[IO.Directory]::Delete($junction)}
  Assert-LocalProfileBackupCheckpoint $saved
  $junction=Join-Path $backup 'linked'
  $null=New-Item -ItemType Junction -Path $junction -Target $UserProfile
  try {Reject {Assert-LocalProfileBackupCheckpoint $saved} '*reparse*'} finally {[IO.Directory]::Delete($junction)}
  $inventory=Get-DeploymentPath $Output 'profile-files.json'
  [IO.File]::WriteAllText($inventory,'[{"relative":"..\\..\\profile\\model.dat"}]')
  Reject {Read-ProfileBackup $backup} '*inventory*'
  Reject {Assert-LocalProfileBackupCheckpoint $saved} '*inventory*'
  Write-Output 'PASS: Prod-only local backup, legacy layouts, independent bytes, SQLite, private path and resume binding'
} finally {
  $env:LOCALAPPDATA=$priorLocal
  if([IO.Path]::GetDirectoryName($root) -ine ([IO.Path]::GetFullPath([IO.Path]::GetTempPath())).TrimEnd('\') -or
     (Split-Path -Leaf $root) -cnotmatch '^profile-backup-[0-9a-f]{32}$'){throw 'Unexpected fixture root'}
  if((Get-Item -LiteralPath $root -Force).Attributes -band [IO.FileAttributes]::ReparsePoint){throw 'Reparse fixture root'}
  [IO.Directory]::Delete($root,$true)
}
