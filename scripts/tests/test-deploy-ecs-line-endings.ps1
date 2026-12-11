param([string]$Operator=(Join-Path $PSScriptRoot '../deploy-ecs.ps1'))
$ErrorActionPreference='Stop'
$errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($Operator,[ref]$null,[ref]$errors)
if($errors){throw ($errors | Out-String)}
$names=@('Set-ReleaseEnvironment','Assert-LocalWindowsPath','Assert-NoReparseAncestor','Assert-ExecutionPolicyPreflight','Get-ValidatedNativeGit','Initialize-ReleasePaths')
foreach($f in $ast.FindAll({param($n)$n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -in $names},$true)){
  . ([scriptblock]::Create($f.Extent.Text))
}
function Report-Status([string]$Message){}
$gitExe=Get-ValidatedNativeGit
function CheckGit([string[]]$Arguments){
  & $gitExe @Arguments | Out-Null
  if($LASTEXITCODE -ne 0){throw ('Fixture Git failed: '+($Arguments -join ' '))}
}
$root=Join-Path ([IO.Path]::GetTempPath()) ('semantier-source-bytes-'+[guid]::NewGuid().ToString('N'))
$Repository=Join-Path $root 'source'
$callerLocation=Get-Location
$script:releaseEnvironment=@{}
try {
  $null=[IO.Directory]::CreateDirectory((Join-Path $Repository 'scripts/bundles'))
  $null=[IO.Directory]::CreateDirectory((Join-Path $Repository 'pm'))
  $utf8=[Text.UTF8Encoding]::new($false)
  [IO.File]::WriteAllText((Join-Path $Repository 'scripts/bundles/desktop.py'),"fixture`n",$utf8)
  [IO.File]::WriteAllText((Join-Path $Repository 'pm/lock.json'),'{"packages":{}}',$utf8)
  $notice='MODEL-NOTICE.txt'
  [IO.File]::WriteAllText((Join-Path $Repository $notice),"LF fixture`nsecond line`n",$utf8)
  Set-Location $Repository
  CheckGit @('-C',$Repository,'init','-q')
  CheckGit @('-C',$Repository,'-c','core.autocrlf=false','-c','core.eol=lf','add','.')
  CheckGit @('-C',$Repository,'-c','user.name=Fixture','-c','user.email=fixture@example.invalid','commit','-qm','fixture')
  $sha=(Get-FileHash -LiteralPath (Join-Path $Repository $notice)).Hash
  CheckGit @('-C',$Repository,'config','--local','core.autocrlf','true')
  CheckGit @('-C',$Repository,'config','--local','core.eol','crlf')
  $env:GIT_CONFIG_COUNT='3'
  $env:GIT_CONFIG_KEY_0='core.autocrlf';$env:GIT_CONFIG_VALUE_0='true'
  $env:GIT_CONFIG_KEY_1='core.eol';$env:GIT_CONFIG_VALUE_1='crlf'
  $env:GIT_CONFIG_KEY_2='core.quotePath';$env:GIT_CONFIG_VALUE_2='false'
  $BuildCache=Join-Path $root 'cache';$Output=Join-Path $root 'output'
  $VersionState=Join-Path $root 'ledger.json';$SetupExe=Join-Path $root 'unused.exe'
  $BuildPython=Join-Path $PSHOME 'pwsh.exe';$Node=$BuildPython
  $LocalOnly=$true;$BuildOnly=$true
  $AcceptanceNodeModules='';$CredentialsEnv='';$ChannelRecoveryMsix=''
  $ExpectedRuntimeCommit='';$Commit='';$ToolingQualification=''
  Initialize-ReleasePaths
  $a=& $gitExe -C $Repository config --get core.autocrlf
  $e=& $gitExe -C $Repository config --get core.eol
  $q=& $gitExe -C $Repository config --get core.quotePath
  if($a -cne 'false' -or $e -cne 'lf' -or $q -cne 'false'){throw 'Inherited Git config mismatch'}
  $clone=Join-Path $root 'clone';$stage=Join-Path $root 'stage'
  CheckGit @('clone','--no-local','-q',$Repository,$clone)
  CheckGit @('-C',$Repository,'worktree','add','--detach','-q',$stage,'HEAD')
  foreach($dir in @($clone,$stage)){
    if((Get-FileHash -LiteralPath (Join-Path $dir $notice)).Hash -cne $sha){throw 'Raw byte mismatch'}
  }
  if((& $gitExe -C $Repository config --local --get core.autocrlf) -cne 'true'){throw 'Local config changed'}
  CheckGit @('-C',$Repository,'worktree','remove',$stage)
  'NATIVE_RELEASE_INITIALIZATION_DESCENDANT_CLONE_WORKTREE_RAW_BYTES_PASS'
} finally {
  Set-Location $callerLocation
  if(Test-Path -LiteralPath $root){Remove-Item -LiteralPath $root -Recurse -Force}
}
