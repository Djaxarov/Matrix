cd Matrix
git init -b main
git add .
git commit -m "chore(PA-001): scaffold Matrix project and deterministic seed setup"
git remote add origin https://github.com
git push -u origin main
git tag -a pre-alpha-001 -m "PA-001 Matrix skeleton and seed reproducibility"
git push origin pre-alpha-001
