{{/*
Expand the name of the chart.
*/}}
{{- define "giskard-wb-api.name" -}}
{{- default .Chart.Name .Values.nameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Create a default fully qualified app name.
We truncate at 63 chars because some Kubernetes name fields are limited to this (by the DNS naming spec).
If release name contains chart name it will be used as a full name.
*/}}
{{- define "giskard-wb-api.fullname" -}}
{{- if .Values.fullnameOverride }}
{{- .Values.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- $name := default .Chart.Name .Values.nameOverride }}
{{- if contains $name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name $name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Create chart name and version as used by the chart label.
*/}}
{{- define "giskard-wb-api.chart" -}}
{{- printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
Common labels
*/}}
{{- define "giskard-wb-api.labels" -}}
helm.sh/chart: {{ include "giskard-wb-api.chart" . }}
{{ include "giskard-wb-api.selectorLabels" . }}
{{- if .Chart.AppVersion }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
{{- end }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{/*
Selector labels
*/}}
{{- define "giskard-wb-api.selectorLabels" -}}
app.kubernetes.io/name: {{ include "giskard-wb-api.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{/*
Create the name of the service account to use
*/}}
{{- define "giskard-wb-api.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "giskard-wb-api.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{/*
Name of the Secret holding credentials.
*/}}
{{- define "giskard-wb-api.secretName" -}}
{{- default (include "giskard-wb-api.fullname" .) .Values.secrets.existingSecret }}
{{- end }}

{{/*
Credential config keys: the fixed ones, plus stores.<name>.<credential> for named stores.
*/}}
{{- define "giskard-wb-api.knownCredentials" -}}
minio.access_key, minio.secret_key, minio.job_access_key, minio.job_secret_key, skypilot.service_account_token, stores.<name>.{access_key,secret_key,job_access_key,job_secret_key}
{{- end }}
{{- define "giskard-wb-api.isCredential" -}}
{{- if or (has . (list "minio.access_key" "minio.secret_key" "minio.job_access_key" "minio.job_secret_key" "skypilot.service_account_token")) (regexMatch "^stores\\.[a-z][a-z0-9_]{0,31}\\.(access_key|secret_key|job_access_key|job_secret_key)$" .) }}true{{- end }}
{{- end }}

{{/*
True when the server config uses the minio section (rather than only named stores).
*/}}
{{- define "giskard-wb-api.usesMinio" -}}
{{- if (.Values.config.minio | default dict).endpoint }}true{{- end }}
{{- end }}

{{/*
Volume items mounting an existing Secret's keys (secrets.keys: config key ->
key name in the Secret) as files named by the config key the server reads.
*/}}
{{- define "giskard-wb-api.secretItems" -}}
{{- $keys := .Values.secrets.keys | default dict }}
{{- range $configKey, $secretKey := $keys }}
{{- if not (include "giskard-wb-api.isCredential" $configKey) }}
{{- fail (printf "secrets.keys.\"%s\" is not a credential; expected one of: %s" $configKey (include "giskard-wb-api.knownCredentials" $)) }}
{{- end }}
{{- end }}
{{- range $configKey, $secretKey := $keys }}
{{- if $secretKey }}
- key: {{ $secretKey | quote }}
  path: {{ $configKey }}
{{- end }}
{{- end }}
{{- end }}

{{/*
Config-key prefix of a store's credentials: minio.* for minio, else stores.<name>.*.
*/}}
{{- define "giskard-wb-api.credPrefix" -}}
{{- if eq . "minio" }}minio{{ else }}stores.{{ . }}{{ end }}
{{- end }}

{{/*
True when the chart creates the main Secret (secrets.create, no existingSecret,
and at least one non-empty value).
*/}}
{{- define "giskard-wb-api.createsSecret" -}}
{{- if and .Values.secrets.create (not .Values.secrets.existingSecret) }}
{{- range $k, $v := (.Values.secrets.values | default dict) }}{{ if $v }}true{{ end }}{{ end }}
{{- end }}
{{- end }}

{{/*
Sources of the projected secrets volume: the main Secret (secrets.existingSecret
or the chart-created one) plus one existing Secret per store (secrets.stores).
Fails when a store in use has no access_key/secret_key, or two sources set the
same credential.
*/}}
{{- define "giskard-wb-api.secretSources" -}}
{{- $main := dict }}
{{- if .Values.secrets.existingSecret }}
{{- range $k, $v := (.Values.secrets.keys | default dict) }}{{ if $v }}{{ $_ := set $main $k true }}{{ end }}{{ end }}
{{- else if include "giskard-wb-api.createsSecret" . }}
{{- range $k, $v := (.Values.secrets.values | default dict) }}{{ if $v }}{{ $_ := set $main $k true }}{{ end }}{{ end }}
{{- end }}
{{- $usesMinio := include "giskard-wb-api.usesMinio" . }}
{{- $configStores := .Values.config.stores | default dict }}
{{- $storeSecrets := .Values.secrets.stores | default dict }}
{{- $all := deepCopy $main }}
{{- $storeItems := dict }}
{{- range $name, $s := $storeSecrets }}
{{- $s = $s | default dict }}
{{- if not (or (and (eq $name "minio") $usesMinio) (hasKey $configStores $name)) }}
{{- fail (printf "secrets.stores.%s: no such store (config.minio.endpoint or config.stores.%s)" $name $name) }}
{{- end }}
{{- if not $s.existingSecret }}
{{- fail (printf "secrets.stores.%s.existingSecret is required" $name) }}
{{- end }}
{{- $keys := merge (deepCopy ($s.keys | default dict)) (dict "access_key" "access_key" "secret_key" "secret_key") }}
{{- $prefix := include "giskard-wb-api.credPrefix" $name }}
{{- $items := list }}
{{- range $cred, $key := $keys }}
{{- if not (has $cred (list "access_key" "secret_key" "job_access_key" "job_secret_key")) }}
{{- fail (printf "secrets.stores.%s.keys.%s is not a credential; expected access_key, secret_key, job_access_key or job_secret_key" $name $cred) }}
{{- end }}
{{- if $key }}
{{- $path := printf "%s.%s" $prefix $cred }}
{{- if hasKey $main $path }}
{{- fail (printf "%s is set both in secrets.stores.%s and in the main Secret (secrets.keys / secrets.values); set it in one place" $path $name) }}
{{- end }}
{{- $_ := set $all $path true }}
{{- $items = append $items (dict "key" $key "path" $path) }}
{{- end }}
{{- end }}
{{- $_ := set $storeItems $name $items }}
{{- end }}
{{- $required := keys $configStores | sortAlpha }}
{{- if $usesMinio }}{{ $required = prepend $required "minio" }}{{ end }}
{{- range $name := $required }}
{{- range $cred := list "access_key" "secret_key" }}
{{- $path := printf "%s.%s" (include "giskard-wb-api.credPrefix" $name) $cred }}
{{- if not (hasKey $all $path) }}
{{- fail (printf "no %s: set secrets.stores.%s.existingSecret, or %s in secrets.keys (with existingSecret) or secrets.values" $path $name $path) }}
{{- end }}
{{- end }}
{{- end }}
{{- if not (empty $main) }}
- secret:
    name: {{ include "giskard-wb-api.secretName" . }}
    {{- if .Values.secrets.existingSecret }}
    items:
      {{- include "giskard-wb-api.secretItems" . | trim | nindent 6 }}
    {{- end }}
{{- end }}
{{- range $name := keys $storeItems | sortAlpha }}
- secret:
    name: {{ (get $storeSecrets $name).existingSecret }}
    items:
      {{- toYaml (get $storeItems $name) | nindent 6 }}
{{- end }}
{{- end }}

{{/*
Name of the PVC for the SQLite database.
*/}}
{{- define "giskard-wb-api.pvcName" -}}
{{- default (printf "%s-data" (include "giskard-wb-api.fullname" .)) .Values.persistence.existingClaim }}
{{- end }}

{{/*
Server configuration: user values plus the settings the chart controls.
Fails rendering when a required setting is missing.
*/}}
{{- define "giskard-wb-api.config" -}}
{{- $c := deepCopy .Values.config }}
{{- $stores := get $c "stores" | default dict }}
{{- if not (include "giskard-wb-api.usesMinio" .) }}
{{- if empty $stores }}
{{- fail "config.minio.endpoint is required (or define stores in config.stores)" }}
{{- end }}
{{- $_ := unset $c "minio" }}
{{- end }}
{{- range $name, $store := $stores }}
{{- range $cred := list "access_key" "secret_key" "job_access_key" "job_secret_key" }}
{{- if hasKey ($store | default dict) $cred }}
{{- fail (printf "config.stores.%s.%s is a credential; set it via secrets instead" $name $cred) }}
{{- end }}
{{- end }}
{{- end }}
{{- range $path := list "oidc.issuer" "oidc.audience" "storage.results_location" "storage.allowed_trainer_locations" "storage.allowed_dataset_locations" "runs.gpus" }}
{{- $parts := splitList "." $path }}
{{- if empty (get (get $c (first $parts) | default dict) (last $parts)) }}
{{- fail (printf "config.%s is required" $path) }}
{{- end }}
{{- end }}
{{- range $path := list "minio.access_key" "minio.secret_key" "minio.job_access_key" "minio.job_secret_key" "skypilot.service_account_token" }}
{{- $parts := splitList "." $path }}
{{- if hasKey (get $c (first $parts) | default dict) (last $parts) }}
{{- fail (printf "config.%s is a credential; set it via secrets instead" $path) }}
{{- end }}
{{- end }}
{{- if hasKey $c "secrets_dir" }}
{{- fail "config.secrets_dir is set by the chart" }}
{{- end }}
{{- $server := get $c "server" | default dict }}
{{- $_ := set $server "host" "0.0.0.0" }}
{{- $_ := set $server "port" (int .Values.containerPort) }}
{{- $_ := set $server "database_path" "/data/giskard-wb-api.db" }}
{{- $_ := set $c "server" $server }}
{{- $sky := get $c "skypilot" | default dict }}
{{- $_ := set $sky "api_server_endpoint" (include "giskard-wb-api.skypilotEndpoint" .) }}
{{- $_ := set $c "skypilot" $sky }}
{{- $_ := set $c "secrets_dir" "/etc/giskard-wb-api/secrets" }}
{{- toYaml $c }}
{{- end }}

{{/*
Name of the bundled SkyPilot release resources (mirrors skypilot.fullname in the subchart).
*/}}
{{- define "giskard-wb-api.skypilotFullname" -}}
{{- default .Release.Name .Values.skypilot.fullnameOverride | trunc 63 | trimSuffix "-" }}
{{- end }}

{{/*
SkyPilot API server endpoint: explicit config, else the bundled server.
*/}}
{{- define "giskard-wb-api.skypilotEndpoint" -}}
{{- $endpoint := (.Values.config.skypilot | default dict).api_server_endpoint }}
{{- if $endpoint }}
{{- $endpoint }}
{{- else if .Values.skypilot.enabled }}
{{- printf "http://%s-api-service.%s.svc.cluster.local" (include "giskard-wb-api.skypilotFullname" .) .Release.Namespace }}
{{- else }}
{{- fail "config.skypilot.api_server_endpoint is required when skypilot.enabled is false" }}
{{- end }}
{{- end }}
