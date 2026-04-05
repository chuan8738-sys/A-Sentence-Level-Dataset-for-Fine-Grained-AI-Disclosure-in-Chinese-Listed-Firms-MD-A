# Run this script after Git is installed and available on the machine.

$repo = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Initializing Git repository in $repo"

git -C $repo init -b main
git -C $repo status

Write-Host ""
Write-Host "Optional next steps:"
Write-Host "  git -C $repo add ."
Write-Host '  git -C $repo commit -m "Initial public release package"'
