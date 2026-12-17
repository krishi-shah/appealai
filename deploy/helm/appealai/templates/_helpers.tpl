{{- define "appealai.labels" -}}
app.kubernetes.io/part-of: appealai
app.kubernetes.io/instance: {{ .Release.Name }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "appealai.apiEnv" -}}
- name: APPEALAI_DATABASE_URL
  valueFrom:
    secretKeyRef: { name: {{ .Values.secretName }}, key: APPEALAI_DATABASE_URL }
- { name: APPEALAI_LLM_BASE_URL, value: "http://model-server:8080/v1" }
- { name: APPEALAI_OTLP_ENDPOINT, value: "http://phoenix:6006" }
- { name: APPEALAI_DATA_DIR, value: /data }
{{- end }}
