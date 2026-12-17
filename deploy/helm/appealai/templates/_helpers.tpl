{{- define "appealai.labels" -}}
app.kubernetes.io/part-of: appealai
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}
