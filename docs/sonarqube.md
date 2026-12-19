# SonarQube / SonarCloud

JarvisAI can run a non-blocking SonarQube or SonarCloud scan from GitHub Actions (`.github/workflows/sonarqube.yml`). Until `SONAR_TOKEN` is set, the workflow exits successfully and logs that the scan was skipped.

Existing CI (lint, pytest, coverage, Bandit) is unchanged. The Sonar workflow does not rerun pytest; coverage stays in the Jarvis CI/CD job.

## 1. Add the `SONAR_TOKEN` secret

1. Create a token in SonarCloud or your SonarQube server.
2. In GitHub: **Settings → Secrets and variables → Actions → Secrets**.
3. Add a repository secret named `SONAR_TOKEN`.

Fork pull requests cannot read repository secrets, so those scans skip the same way.

## 2. Optional repository variables

In **Settings → Secrets and variables → Actions → Variables**:

| Variable | Purpose |
| --- | --- |
| `SONAR_PROJECT_KEY` | Project key. If unset, the workflow uses `Owner_Repo` (for this repository, `MastaTrill_JarvisAI`). |
| `SONAR_ORGANIZATION` | SonarCloud organization key. Required for SonarCloud. Omit for self-hosted SonarQube. |
| `SONAR_HOST_URL` | Self-hosted SonarQube URL. If unset, the workflow uses `https://sonarcloud.io`. |

`sonar-project.properties` leaves `sonar.projectKey` and `sonar.organization` unset on purpose. The workflow passes them with `-D` flags from the variables above.

Create the matching project on SonarCloud or SonarQube before the first real scan.

## 3. Make the check required later

Leave the check optional until scans succeed on `main` and on a pull request.

Then, in **Settings → Branches** (or rulesets) for `main`:

1. Enable required status checks.
2. Add **SonarQube Scan**.
3. Keep existing required checks (Jarvis CI/CD, security audit, and any others you already enforce).

The scan step uses `continue-on-error: true`, so a Sonar outage does not fail the job. After you confirm scans are reliable, you can remove that flag if you want Sonar failures to fail the workflow. Branch protection still decides whether the check is required for merge.
