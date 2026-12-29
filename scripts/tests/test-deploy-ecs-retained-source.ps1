# Two local Prod runs share a disposable, exact native checkout and nothing else.
param([string]$Operator=(Join-Path $PSScriptRoot '../deploy-ecs.ps1'))
$ErrorActionPreference='Stop'
$ResumeSigned=$false
$RetireRollbackBuild='';$RetireRollbackSha256='';$ChannelRecoveryMsix=''
Set-StrictMode -Version Latest
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Operator,[ref]$null,[ref]$errors)
if($errors){throw ($errors | Out-String)}
foreach($fn in $ast.FindAll({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst]},$true)){
  . ([scriptblock]::Create($fn.Extent.Text))
}
$native=$IsWindows
if(!$native){
  # Only the Git algorithm is portable. Windows fixed-drive and process
  # inspection remain native gates; no Linux result qualifies either gate.
  function git.exe { & /usr/bin/git @args }
  function Get-CimInstance { param($ClassName) return @() }
}
function Report-Status([string]$Message) {}
function Require([bool]$Condition,[string]$Message){if(!$Condition){throw $Message}}
function Reject([scriptblock]$Action,[string]$Message){
  $rejected=$false
  try{& $Action}catch{$rejected=$true}
  Require $rejected $Message
}
$root=Join-Path ([IO.Path]::GetTempPath()) ('semantier-worktree-'+[guid]::NewGuid().ToString('N'))
$Repository=Join-Path $root 'hermes-agent'
$Output=Join-Path $root 'run-one'
$BuildSource=Join-Path $Output 'source'
$BuildCache=Join-Path $root 'cache'
$utf8=[Text.UTF8Encoding]::new($false)
$WhatIfPreference=$false
$BuildMode='Prod'
$script:sourceLease=$null;$script:sourceOwner=$null;$script:sourceRecreated=$false
$script:retainedLease=$null
$script:statusLog=$null
$script:SourceBinding=@{runtimeHead='fixture';hermesGitlink='fixture';toolingHermesHead='fixture'}
New-Item -ItemType Directory -Path $Repository,$BuildCache | Out-Null
try {
  [IO.File]::WriteAllText((Join-Path $Repository '.gitignore'),"node_modules/`napps/`n")
  [IO.File]::WriteAllText((Join-Path $Repository 'app.txt'),'pinned')
  [IO.File]::WriteAllText((Join-Path $Repository 'package-lock.json'),'{"packages":{"node_modules/fixture-workspace":{"link":true,"resolved":"apps/workspace"}}}')
  [IO.File]::WriteAllText((Join-Path $Repository 'MODEL-NOTICE.txt'),"LF notice`n")
  Run 'git.exe' @('-C',$Repository,'init','-q')
  Run 'git.exe' @('-C',$Repository,'add','.')
  Run 'git.exe' @('-C',$Repository,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','pinned')
  $Commit=Get-SourceGit $Repository @('rev-parse','HEAD')
  Run 'git.exe' @('-C',$Repository,'config','core.autocrlf','true')
  [IO.File]::WriteAllText((Join-Path $Repository 'app.txt'),'moving head')
  Run 'git.exe' @('-C',$Repository,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qam','moving')
  if($native){
    $UserProfile='';$CredentialsEnv='';$AcceptanceNodeModules='';$BuildPython='';$Node='';$SignTool=''
    $VersionState=Join-Path $root 'version-ledger.json';$SetupExe=Join-Path $root 'release/setup.exe'
    $Output='D:\repo\deliverables\work\ecs-deploy-20990101-000000-12345678';$BuildSource=''
    Set-RunBuildSource
    $one=$BuildSource
    $Output='D:\repo\deliverables\work\ecs-deploy-20990101-000000-87654321';$BuildSource=''
    Set-RunBuildSource
    Require ($BuildSource -ine $one) 'Run sources collided'
    $BuildSource=''
    Set-RunBuildSource -Reuse
    Require ($BuildSource -ieq 'D:\repo\deliverables\work\desktop-native-x64\source') 'Persistent source path mismatch'
    $BuildSource=$one
    Reject {Set-RunBuildSource} 'Cross-run source accepted'
    $Output='D:\repo\deliverables\work';$BuildSource=''
    Reject {Set-RunBuildSource} 'Work root accepted as run'
  }
  # Real detached checkouts at a fixed editable path under one lease.
  $script:retainedLease=$null
  function Close-FixtureSource {
    if($script:retainedLease){$script:retainedLease.Dispose();$script:retainedLease=$null}
    if($script:sourceLease){$script:sourceLease.Dispose();$script:sourceLease=$null}
    $script:sourceOwner=$null
    $script:sourceRecreated=$false
  }
  $savedCommit=$Commit
  $BuildSource=''
  $Output=Join-Path $root 'ecs-deploy-20990101-000001-00000001'
  $BuildSource=Join-Path $root 'desktop-native-x64/source'
  $WhatIfPreference=$true
  Initialize-LocalBuildSource $BuildSource $Commit
  Require (!(Test-Path -LiteralPath (Split-Path -Parent $BuildSource))) 'Retained plan mutated source'
  $WhatIfPreference=$false
  Initialize-LocalBuildSource $BuildSource $Commit
  $verified=@(Get-Content -LiteralPath $script:statusLog | Where-Object { $_.Trim() } |
    ForEach-Object { $_ | ConvertFrom-Json } | Where-Object type -eq 'source-verified')
  Require ($verified.Count -eq 1 -and $verified[0].operation.seconds -ge 0 -and
           $verified[0].operation.startedAt -and $verified[0].commit -ceq $Commit) 'Missing exact source preparation duration'
  Require ($null -ne $script:retainedLease) 'No cross-run lease'
  $lock=Join-Path (Split-Path -Parent $BuildSource) '.source.lock'
  Reject {[IO.File]::Open($lock,'Open','ReadWrite','None').Dispose()} 'Concurrent stage writer admitted'
  $installed=Join-Path $BuildSource 'node_modules'
  [IO.Directory]::CreateDirectory($installed) | Out-Null
  [IO.File]::WriteAllText((Join-Path $installed 'retained.txt'),'unchanged')
  Require ((Remove-OwnedBuildSource) -ceq 'RETAINED') 'No retained checkout'
  Close-FixtureSource
  $Output=Join-Path $root 'ecs-deploy-20990101-000002-00000002'
  $Commit=Get-SourceGit $Repository @('rev-parse','HEAD')
  $tracked=Join-Path $BuildSource 'app.txt'
  [IO.File]::WriteAllText($tracked,'private')
  Reject {Initialize-LocalBuildSource $BuildSource $Commit} 'Dirty retained source adopted'
  Close-FixtureSource
  Require ([IO.File]::ReadAllText($tracked) -ceq 'private') 'Changed tracked bytes discarded'
  [IO.File]::WriteAllText($tracked,'pinned')
  $untracked=Join-Path $BuildSource 'unique.txt'
  [IO.File]::WriteAllText($untracked,'private')
  Reject {Initialize-LocalBuildSource $BuildSource $Commit} 'Foreign work accepted'
  Close-FixtureSource
  Remove-Item -LiteralPath $untracked
  $journal=Join-Path (Split-Path -Parent $BuildSource) 'owner.json'
  $priorBytes=[IO.File]::ReadAllBytes($journal)
  $forged=Get-Content $journal -Raw | ConvertFrom-Json
  $forged.owner.repository=Join-Path $root 'other'
  Save-Json $forged $journal
  Reject {Initialize-LocalBuildSource $BuildSource $Commit} 'Foreign repository adopted'
  Close-FixtureSource
  [IO.File]::WriteAllBytes($journal,$priorBytes)
  Initialize-LocalBuildSource $BuildSource $Commit
  Require ($script:sourceRecreated -and (Get-SourceGit $BuildSource @('rev-parse','HEAD')) -ceq $Commit) 'Version not advanced'
  Require ([IO.File]::ReadAllText($tracked) -ceq 'moving head') 'Stale application source reused'
  Require ([IO.File]::ReadAllText((Join-Path $installed 'retained.txt')) -ceq 'unchanged') 'Dependency layout lost'
  # Check the actual journal sidecars, never similarly named files in cwd.
  $untouched=Join-Path $root 'untouched.txt'
  [IO.File]::WriteAllText($untouched,'unchanged')
  $temporary=$journal+'.tmp'
  New-Item -ItemType HardLink -Path $temporary -Target $untouched | Out-Null
  try {
    Reject {Save-RetainedOwner $script:sourceOwner 'active' $Commit} 'Linked pending journal accepted'
    Require ([IO.File]::ReadAllText($untouched) -ceq 'unchanged') 'Writing journal affected a shared file'
  } finally {
    if(Test-Path -LiteralPath $temporary){[IO.File]::Delete($temporary)}
  }
  # Simulate process exit after a clean switch, before normal finalization.
  Close-FixtureSource
  $interrupted=$Output
  $Output=Join-Path $root 'ecs-deploy-20990101-000003-00000003'
  Reject {Initialize-LocalBuildSource $BuildSource $Commit} 'Different run adopted an interrupted lease'
  Close-FixtureSource
  $Output=$interrupted
  # A later retry wrote its owner event but exited before publishing owner.json.
  # The exact original owner must still exist in this run's log.
  $retry=Get-Content -LiteralPath $journal -Raw | ConvertFrom-Json
  $retry.owner.pid=2147483646
  $script:statusLog=Get-DeploymentPath $Output 'checkpoints.jsonl'
  Write-RunEvent @{type='source-owner';owner=$retry.owner}
  $authentic=[IO.File]::ReadAllBytes($journal)
  $retry.owner.pid=2147483645
  Save-Json $retry $journal
  Reject {Initialize-LocalBuildSource $BuildSource $Commit} 'Unwitnessed owner adopted during interrupted retry'
  Close-FixtureSource
  [IO.File]::WriteAllBytes($journal,$authentic)
  Initialize-LocalBuildSource $BuildSource $Commit
  Require ((Remove-OwnedBuildSource) -ceq 'RETAINED') 'Interrupted checkout was not recovered'
  Close-FixtureSource
  Run 'git.exe' @('-C',$Repository,'worktree','remove','--force',$BuildSource)
  $Commit=$savedCommit
  Write-Output 'STABLE_NATIVE_SOURCE: PASS'
} finally {
  if($script:retainedLease){$script:retainedLease.Dispose()}
  if($script:sourceLease){$script:sourceLease.Dispose()}
  $resolved=[IO.Path]::GetFullPath($root)
  if([IO.Path]::GetDirectoryName($resolved) -ine [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetTempPath()) -or
     (Split-Path -Leaf $resolved) -cnotmatch '^semantier-worktree-[0-9a-f]{32}$'){throw 'Fixture escaped temporary directory'}
  Assert-NoReparseAncestor $resolved
  Remove-Item -LiteralPath $resolved -Force -Recurse
}
