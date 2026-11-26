$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot -Parent
Push-Location "$root\frontend"
try {
  pnpm exec tsc --noEmit
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
  pnpm exec vite build
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
  Pop-Location
}
