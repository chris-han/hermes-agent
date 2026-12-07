$ErrorActionPreference='Stop'
$operator=Join-Path $PSScriptRoot '../deploy-ecs.ps1'
$parseErrors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($operator,[ref]$null,[ref]$parseErrors)
if($parseErrors){throw ($parseErrors | Out-String)}
$sync=$ast.Find({param($node) $node -is [Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Update-GitHubMainSource'},$true)
if(!$sync){throw 'Missing function: Update-GitHubMainSource'}
. ([scriptblock]::Create($sync.Extent.Text))

$script:git=if($IsWindows){'git.exe'}else{'git'}
$script:commands=[Collections.Generic.List[string]]::new()
function Invoke-TestGit([string]$Directory,[string[]]$Arguments) {
  $result=& $script:git -C $Directory @Arguments 2>&1
  if($LASTEXITCODE -ne 0){throw "git failed ($LASTEXITCODE): $($Arguments -join ' ')`n$($result -join "`n")"}
  return ($result -join "`n").Trim()
}
function Get-SourceGit([string]$Root,[string[]]$Arguments,[string]$Git='git.exe') {
  return Invoke-TestGit $Root $Arguments
}
function Run([string]$Tool,[string[]]$Arguments) {
  $script:commands.Add(($Arguments -join ' '))
  $result=& $Tool @Arguments 2>&1
  if($LASTEXITCODE -ne 0){throw "$Tool failed ($LASTEXITCODE): $($Arguments -join ' ')`n$($result -join "`n")"}
}

function Assert([bool]$Condition,[string]$Message) { if(!$Condition){throw $Message} }
function New-ConfiguredRepo([string]$Path,[switch]$Bare) {
  $init=if($Bare){@('init','--bare','--initial-branch=main',$Path)}else{@('init','--initial-branch=main',$Path)}
  $result=& $script:git @init 2>&1
  if($LASTEXITCODE -ne 0){throw "git init failed: $($result -join "`n")"}
  if(!$Bare){
    Invoke-TestGit $Path @('config','user.name','One-way fixture') | Out-Null
    Invoke-TestGit $Path @('config','user.email','one-way@example.invalid') | Out-Null
  }
}

$root=Join-Path ([IO.Path]::GetTempPath()) ('hermes-one-way-sync-'+[guid]::NewGuid().ToString('N'))
$childRemote=Join-Path $root 'child.git'; $childSeed=Join-Path $root 'child-seed'
$runtimeRemote=Join-Path $root 'runtime.git'; $runtimeSeed=Join-Path $root 'runtime-seed'
$runtime=Join-Path $root 'runtime'
try {
  New-Item -ItemType Directory $root | Out-Null
  New-ConfiguredRepo $childRemote -Bare
  New-ConfiguredRepo $childSeed
  Invoke-TestGit $childSeed @('remote','add','origin',$childRemote) | Out-Null
  [IO.File]::WriteAllText((Join-Path $childSeed 'child.txt'),'v1')
  Invoke-TestGit $childSeed @('add','child.txt') | Out-Null
  Invoke-TestGit $childSeed @('commit','-m','child v1') | Out-Null
  Invoke-TestGit $childSeed @('push','origin','main') | Out-Null

  New-ConfiguredRepo $runtimeRemote -Bare
  New-ConfiguredRepo $runtimeSeed
  Invoke-TestGit $runtimeSeed @('remote','add','origin',$runtimeRemote) | Out-Null
  $add=& $script:git '-c' 'protocol.file.allow=always' '-C' $runtimeSeed 'submodule' 'add' $childRemote 'hermes-agent' 2>&1
  if($LASTEXITCODE -ne 0){throw "submodule add failed: $($add -join "`n")"}
  Invoke-TestGit $runtimeSeed @('commit','-m','runtime v1') | Out-Null
  Invoke-TestGit $runtimeSeed @('push','origin','main') | Out-Null

  $clone=& $script:git '-c' 'protocol.file.allow=always' 'clone' $runtimeRemote $runtime 2>&1
  if($LASTEXITCODE -ne 0){throw "runtime clone failed: $($clone -join "`n")"}
  $submodule=& $script:git '-c' 'protocol.file.allow=always' '-C' $runtime 'submodule' 'update' '--init' '--checkout' '--' 'hermes-agent' 2>&1
  if($LASTEXITCODE -ne 0){throw "initial submodule update failed: $($submodule -join "`n")"}

  # Publish a child revision and then a parent commit that pins it, exactly as
  # the WSL child-first source flow does.
  [IO.File]::WriteAllText((Join-Path $childSeed 'child.txt'),'v2')
  Invoke-TestGit $childSeed @('add','child.txt') | Out-Null
  Invoke-TestGit $childSeed @('commit','-m','child v2') | Out-Null
  Invoke-TestGit $childSeed @('push','origin','main') | Out-Null
  Invoke-TestGit (Join-Path $runtimeSeed 'hermes-agent') @('fetch','origin','main') | Out-Null
  $childPin=Invoke-TestGit (Join-Path $runtimeSeed 'hermes-agent') @('rev-parse','FETCH_HEAD^{commit}')
  Invoke-TestGit (Join-Path $runtimeSeed 'hermes-agent') @('checkout','--detach',$childPin) | Out-Null
  Invoke-TestGit $runtimeSeed @('add','hermes-agent') | Out-Null
  Invoke-TestGit $runtimeSeed @('commit','-m','pin child v2') | Out-Null
  Invoke-TestGit $runtimeSeed @('push','origin','main') | Out-Null

  $script:commands.Clear()
  $result=Update-GitHubMainSource $runtime $script:git
  $parentHead=Invoke-TestGit $runtime @('rev-parse','HEAD')
  $remoteHead=Invoke-TestGit $runtimeRemote @('rev-parse','refs/heads/main')
  $pinnedLine=Invoke-TestGit $runtime @('ls-tree','HEAD','hermes-agent')
  if($pinnedLine -notmatch '^160000 commit ([a-f0-9]{40})\s+hermes-agent$'){throw 'Parent commit has no valid Hermes gitlink.'}
  $expectedChild=$Matches[1]
  $actualChild=Invoke-TestGit (Join-Path $runtime 'hermes-agent') @('rev-parse','HEAD')
  Assert ($result -ceq $expectedChild) 'Sync did not return the exact child gitlink.'
  Assert ($parentHead -ceq $remoteHead) 'Runtime did not fast-forward to the exact GitHub main tip.'
  Assert ($actualChild -ceq $expectedChild) 'Hermes HEAD does not match the exact Runtime gitlink.'
  Assert (!(Invoke-TestGit $runtime @('status','--porcelain','--untracked-files=all'))) 'Runtime checkout is dirty after sync.'
  Assert (!(Invoke-TestGit (Join-Path $runtime 'hermes-agent') @('status','--porcelain','--untracked-files=all'))) 'Hermes checkout is dirty after sync.'
  Assert (($script:commands -join "`n") -match 'fetch') 'Sync did not fetch GitHub.'
  Assert (($script:commands -join "`n") -match 'merge --ff-only origin/main') 'Sync did not use fast-forward-only integration.'
  Assert (($script:commands -join "`n") -match 'submodule update --init --checkout') 'Sync did not check out the exact child pin.'
  Assert (($script:commands -join "`n") -notmatch '\b(add|commit|push)\b') 'Windows source sync attempted a source commit or push.'

  # Dirty Windows edits must survive unchanged and stop before GitHub mutation.
  [IO.File]::WriteAllText((Join-Path $runtime 'local.txt'),'keep me')
  $dirtyHead=Invoke-TestGit $runtime @('rev-parse','HEAD')
  $script:commands.Clear()
  $dirtyStopped=$false
  try { Update-GitHubMainSource $runtime $script:git | Out-Null } catch { $dirtyStopped=$true }
  Assert $dirtyStopped 'Dirty source was not refused.'
  Assert ($script:commands.Count -eq 0) 'Dirty source started synchronization before stopping.'
  Assert ((Invoke-TestGit $runtime @('rev-parse','HEAD')) -ceq $dirtyHead) 'Dirty source HEAD changed.'
  Assert ((Get-Content (Join-Path $runtime 'local.txt') -Raw) -ceq 'keep me') 'Dirty Windows data was changed or discarded.'

  # A divergent local commit is preserved; ff-only refuses to manufacture a
  # merge or push either side.
  Remove-Item -LiteralPath (Join-Path $runtime 'local.txt')
  Invoke-TestGit $runtime @('add','-A') | Out-Null
  $localBase=Invoke-TestGit $runtime @('rev-parse','HEAD')
  [IO.File]::WriteAllText((Join-Path $runtime 'local-unique.txt'),'retain')
  Invoke-TestGit $runtime @('add','local-unique.txt') | Out-Null
  Invoke-TestGit $runtime @('commit','-m','unique local commit') | Out-Null
  $localUnique=Invoke-TestGit $runtime @('rev-parse','HEAD')
  [IO.File]::WriteAllText((Join-Path $runtimeSeed 'remote-advance.txt'),'remote')
  Invoke-TestGit $runtimeSeed @('add','remote-advance.txt') | Out-Null
  Invoke-TestGit $runtimeSeed @('commit','-m','remote advance') | Out-Null
  Invoke-TestGit $runtimeSeed @('push','origin','main') | Out-Null
  $remoteAdvance=Invoke-TestGit $runtimeRemote @('rev-parse','refs/heads/main')
  $script:commands.Clear()
  $divergenceStopped=$false
  try { Update-GitHubMainSource $runtime $script:git | Out-Null } catch { $divergenceStopped=$true }
  Assert $divergenceStopped 'Divergent main did not stop on fast-forward refusal.'
  Assert ((Invoke-TestGit $runtime @('rev-parse','HEAD')) -ceq $localUnique) 'Unique Windows commit was changed.'
  Assert ((Invoke-TestGit $runtimeRemote @('rev-parse','refs/heads/main')) -ceq $remoteAdvance) 'Windows synchronization pushed to GitHub.'
  Assert ((Invoke-TestGit $runtime @('rev-parse','HEAD^')) -ceq $localBase) 'A merge commit was created instead of stopping.'
  Assert (($script:commands -join "`n") -notmatch '\b(add|commit|push)\b') 'Divergent sync attempted a source commit or push.'
  Write-Host 'One-way Windows source synchronization passed.'
} finally {
  if(Test-Path -LiteralPath $root){Remove-Item -LiteralPath $root -Recurse -Force}
}
