import {
  CheckCircle2,
  Cloud,
  Eye,
  EyeOff,
  KeyRound,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
  XCircle,
} from "lucide-react";
import { useEffect, useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  fetchAIStudioModels,
  saveAIStudioSettings,
  testAIStudioKey,
  testRemoteWorker,
} from "@/lib/api";
import { cn } from "@/lib/utils";
import type { AIStudioSettings } from "@/types/studio";

interface StudioSettingsModalProps {
  open: boolean;
  engineUrl: string;
  sidecarOnline: boolean;
  initialSettings: AIStudioSettings;
  remoteWorkerUrl: string;
  onRemoteWorkerUrlChange: (url: string) => void;
  onSaved: (updated: AIStudioSettings) => void;
  onClose: () => void;
}

export function StudioSettingsModal({
  open,
  engineUrl,
  sidecarOnline,
  initialSettings,
  remoteWorkerUrl,
  onRemoteWorkerUrlChange,
  onSaved,
  onClose,
}: StudioSettingsModalProps) {
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [clearSavedKey, setClearSavedKey] = useState(false);
  const [showKey, setShowKey] = useState(false);
  const [polishEnabled, setPolishEnabled] = useState(initialSettings.ai_studio_polish);
  const [geminiModel, setGeminiModel] = useState(initialSettings.gemini_model || "gemini-3.8-flash");
  const [workerInput, setWorkerInput] = useState(remoteWorkerUrl);
  const [commercialSafeOnly, setCommercialSafeOnly] = useState(Boolean(initialSettings.commercial_safe_only));

  const [saving, setSaving] = useState(false);
  const [testingKey, setTestingKey] = useState(false);
  const [testingWorker, setTestingWorker] = useState(false);
  const [loadingModels, setLoadingModels] = useState(false);

  const [liveModels, setLiveModels] = useState<string[]>(
    initialSettings.available_models?.length > 0
      ? initialSettings.available_models
      : ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"]
  );
  const [modelsSource, setModelsSource] = useState<"live" | "defaults">("defaults");
  const [keyStatus, setKeyStatus] = useState<{ ok: boolean; msg: string } | null>(null);
  const [testedVertexAi, setTestedVertexAi] = useState<boolean | null>(null);
  const [workerStatus, setWorkerStatus] = useState<{ ok: boolean; msg: string } | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);

  const refreshLiveModels = async () => {
    if (!sidecarOnline) return;
    setLoadingModels(true);
    try {
      const res = await fetchAIStudioModels(engineUrl);
      if (res.models?.length > 0) {
        setLiveModels(res.models);
        setModelsSource(res.source === "live" ? "live" : "defaults");
      }
    } catch {
      // Keep default model list cleanly on offline or transient fetch failure
    } finally {
      setLoadingModels(false);
    }
  };

  useEffect(() => {
    if (!open) return;
    setApiKeyInput("");
    setClearSavedKey(false);
    setPolishEnabled(initialSettings.ai_studio_polish);
    setGeminiModel(initialSettings.gemini_model || "gemini-3.8-flash");
    setWorkerInput(remoteWorkerUrl || initialSettings.remote_worker_url || "");
    setCommercialSafeOnly(Boolean(initialSettings.commercial_safe_only));
    setLiveModels(
      initialSettings.available_models?.length > 0
        ? initialSettings.available_models
        : ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-4-hydrogen"]
    );
    setModelsSource("defaults");
    setKeyStatus(null);
    setTestedVertexAi(null);
    setWorkerStatus(null);
    setSaveError(null);
    if (sidecarOnline && initialSettings.has_api_key) {
      void refreshLiveModels();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, initialSettings, remoteWorkerUrl, sidecarOnline, engineUrl]);

  if (!open) return null;

  const availableModels = Array.from(new Set([...liveModels, geminiModel].filter(Boolean)));

  const handleTestKey = async () => {
    if (!sidecarOnline) {
      setKeyStatus({ ok: false, msg: "Start the Python sidecar before testing API keys." });
      return;
    }
    setTestingKey(true);
    setKeyStatus(null);
    try {
      const res = await testAIStudioKey(engineUrl, {
        gemini_api_key: apiKeyInput.trim() || undefined,
        gemini_model: geminiModel,
      });
      setKeyStatus({ ok: res.ok, msg: res.message });
      if (res.ok && typeof res.use_vertexai === "boolean") {
        setTestedVertexAi(res.use_vertexai);
      }
      if (res.ok && res.available_models?.length) {
        setLiveModels(res.available_models);
        setModelsSource("live");
      } else if (res.ok && initialSettings.has_api_key) {
        void refreshLiveModels();
      }
    } catch (err) {
      setKeyStatus({
        ok: false,
        msg: err instanceof Error ? err.message : "Failed to verify Gemini API key",
      });
    } finally {
      setTestingKey(false);
    }
  };

  const handleTestWorker = async () => {
    if (!sidecarOnline) {
      setWorkerStatus({ ok: false, msg: "Start the Python sidecar before probing the T4 worker." });
      return;
    }
    const target = workerInput.trim().replace(/[|/]+$/g, "");
    if (!target) {
      setWorkerStatus({ ok: false, msg: "Enter your Kaggle / Colab Cloudflare tunnel URL first." });
      return;
    }
    setWorkerInput(target);
    setTestingWorker(true);
    setWorkerStatus(null);
    try {
      const res = await testRemoteWorker(engineUrl, target);
      setWorkerStatus({
        ok: res.ok,
        msg: res.ok
          ? `Connected (${res.status_code}) at ${res.url}`
          : `Unreachable: ${typeof res.detail === "string" ? res.detail : JSON.stringify(res.detail)}`,
      });
    } catch (err) {
      setWorkerStatus({
        ok: false,
        msg: err instanceof Error ? err.message : "Failed to probe remote T4 worker",
      });
    } finally {
      setTestingWorker(false);
    }
  };

  const handleSave = async () => {
    setSaveError(null);
    const cleanedWorker = workerInput.trim().replace(/[|/]+$/g, "");
    setWorkerInput(cleanedWorker);
    onRemoteWorkerUrlChange(cleanedWorker);
    if (!sidecarOnline) {
      onClose();
      return;
    }
    setSaving(true);
    try {
      const keyPayload = clearSavedKey
        ? ""
        : apiKeyInput.trim()
          ? apiKeyInput.trim()
          : undefined;
      const updated = await saveAIStudioSettings(engineUrl, {
        ...(keyPayload !== undefined ? { gemini_api_key: keyPayload } : {}),
        ...(testedVertexAi !== null ? { use_vertexai: testedVertexAi } : {}),
        ai_studio_polish: polishEnabled,
        gemini_model: geminiModel,
        remote_worker_url: cleanedWorker,
        commercial_safe_only: commercialSafeOnly,
      });
      onSaved(updated);
      onClose();
    } catch (err) {
      setSaveError(err instanceof Error ? err.message : "Failed to save settings");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-[#0B0D10]/80 p-4 backdrop-blur-sm"
      role="dialog"
      aria-modal="true"
      aria-label="Studio Settings"
    >
      <div className="w-full max-w-xl rounded-[6px] border border-[#242933] bg-[#13171E] text-[#E1E2EB] overflow-hidden">
        {/* Header */}
        <div className="flex items-center justify-between border-b border-[#242933] bg-[#181C24] px-4 py-2.5">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-[#4CD7F6]" />
            <h2 className="text-sm font-semibold tracking-[-0.01em] text-[#E1E2EB]">
              AI Studio &amp; Remote T4 Worker Settings
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-[4px] p-1 text-[#94A3B8] hover:bg-[#272A30] hover:text-[#E1E2EB] cursor-pointer"
            aria-label="Close settings"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="space-y-4 p-4 text-xs">
          {/* Google AI Studio Section */}
          <section className="rounded-[4px] border border-[#242933] bg-[#0B0D10] p-3 space-y-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <KeyRound className="h-3.5 w-3.5 text-[#4CD7F6]" />
                  <h3 className="text-[11px] font-semibold uppercase tracking-[0.04em] text-[#E1E2EB]">
                    Free Google AI Studio Dialogue Polisher (Optional)
                  </h3>
                </div>
                <p className="mt-1 text-[11px] text-[#94A3B8] leading-relaxed">
                  Leave OFF for 100% offline local{" "}
                  <span className="font-mono text-[#4EDEA3]">IndicTrans2 CTranslate2</span> (zero quotas). Enable
                  to batch-refine translated dialogue emotion, idioms, and honorifics per chunk with automatic offline fallback.
                </p>
              </div>

              <button
                type="button"
                role="switch"
                aria-checked={polishEnabled}
                onClick={() => setPolishEnabled((prev) => !prev)}
                className={cn(
                  "shrink-0 rounded-[4px] border px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.04em] transition-colors cursor-pointer",
                  polishEnabled
                    ? "border-[#10B981]/60 bg-[#10B981]/20 text-[#4EDEA3]"
                    : "border-[#242933] bg-[#181C24] text-[#94A3B8] hover:text-[#E1E2EB]"
                )}
              >
                {polishEnabled ? "Polish: ON" : "Polish: OFF"}
              </button>
            </div>

            <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
              <div className="sm:col-span-2 space-y-1">
                <div className="flex items-center justify-between">
                  <label className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
                    Gemini API Key (Saved locally in workspace/settings.json)
                  </label>
                  {initialSettings.has_api_key && !clearSavedKey && (
                    <Badge variant="emerald">Saved ({initialSettings.api_key_preview})</Badge>
                  )}
                </div>
                <div className="flex items-center gap-1.5">
                  <div className="relative flex-1">
                    <input
                      type={showKey ? "text" : "password"}
                      value={apiKeyInput}
                      onChange={(e) => {
                        setApiKeyInput(e.target.value);
                        setTestedVertexAi(null);
                        if (e.target.value) setClearSavedKey(false);
                      }}
                      placeholder={
                        initialSettings.has_api_key && !clearSavedKey
                          ? `Saved key (${initialSettings.api_key_preview}) — enter to replace`
                          : "AIza... or AQ.... (AI Studio / Vertex Express key)"
                      }
                      className="h-7 w-full rounded-[4px] border border-[#242933] bg-[#13171E] pl-2.5 pr-8 font-mono text-[11px] text-[#E1E2EB] placeholder:text-[#64748B] focus:border-[#06B6D4] focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => setShowKey((v) => !v)}
                      className="absolute right-2 top-1.5 text-[#64748B] hover:text-[#E1E2EB] cursor-pointer"
                      aria-label={showKey ? "Hide API key" : "Show API key"}
                    >
                      {showKey ? <EyeOff className="h-3.5 w-3.5" /> : <Eye className="h-3.5 w-3.5" />}
                    </button>
                  </div>
                  {initialSettings.has_api_key && !clearSavedKey && (
                    <Button
                      size="sm"
                      variant="outline"
                      onClick={() => {
                        setClearSavedKey(true);
                        setTestedVertexAi(false);
                        setApiKeyInput("");
                      }}
                    >
                      Clear
                    </Button>
                  )}
                </div>
              </div>

              <div className="space-y-1">
                <div className="flex items-center justify-between gap-1">
                  <label className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#94A3B8]">
                    Gemini Model {modelsSource === "live" && <span className="text-[#4EDEA3]">(Live)</span>}
                  </label>
                  <button
                    type="button"
                    onClick={() => void refreshLiveModels()}
                    disabled={!sidecarOnline || loadingModels}
                    title="Refresh available Gemini models from key"
                    className="inline-flex items-center gap-1 text-[10px] text-[#4CD7F6] hover:text-[#E1E2EB] disabled:opacity-40 cursor-pointer"
                  >
                    <RefreshCw className={cn("h-2.5 w-2.5", loadingModels && "animate-spin")} />
                    <span>Refresh</span>
                  </button>
                </div>
                <select
                  value={geminiModel}
                  onChange={(e) => setGeminiModel(e.target.value)}
                  className="h-7 w-full rounded-[4px] border border-[#242933] bg-[#13171E] px-2 font-mono text-[11px] text-[#E1E2EB] focus:border-[#06B6D4] focus:outline-none"
                >
                  {availableModels.map((m) => (
                    <option key={m} value={m}>
                      {m}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <Button
                  size="sm"
                  variant="secondary"
                  disabled={testingKey}
                  onClick={() => void handleTestKey()}
                >
                  {testingKey ? (
                    <Loader2 className="h-3 w-3 animate-spin text-[#4CD7F6]" />
                  ) : (
                    <ShieldCheck className="h-3 w-3 text-[#4CD7F6]" />
                  )}
                  {testingKey ? "Testing..." : "Test AI Studio Key"}
                </Button>
                {initialSettings.use_vertexai && !clearSavedKey && (
                  <span className="rounded-[2px] border border-[#4CD7F6]/30 bg-[#4CD7F6]/10 px-2 py-0.5 font-mono text-[10px] text-[#4CD7F6]">
                    Vertex Express Mode
                  </span>
                )}
              </div>
              {keyStatus && (
                <div
                  title={keyStatus.msg}
                  className={cn(
                    "flex items-start gap-1.5 rounded-[4px] border px-2.5 py-1.5 font-mono text-[10px] leading-snug",
                    keyStatus.ok
                      ? "border-[#10B981]/30 bg-[#10B981]/10 text-[#4EDEA3]"
                      : "border-[#FFB95F]/30 bg-[#FFB95F]/10 text-[#FFB95F]"
                  )}
                >
                  {keyStatus.ok ? (
                    <CheckCircle2 className="mt-0.5 h-3 w-3 shrink-0" />
                  ) : (
                    <XCircle className="mt-0.5 h-3 w-3 shrink-0" />
                  )}
                  <span className="break-words whitespace-normal">{keyStatus.msg}</span>
                </div>
              )}
            </div>
          </section>

          {/* Commercial-Safe License Governance Toggle */}
          <section className="rounded-[4px] border border-[#242933] bg-[#0B0D10] p-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <div className="flex items-center gap-2">
                  <ShieldCheck className="h-3.5 w-3.5 text-[#4EDEA3]" />
                  <h3 className="text-[11px] font-semibold uppercase tracking-[0.04em] text-[#E1E2EB]">
                    Commercial-Safe Only (Strict License Filter)
                  </h3>
                </div>
                <p className="mt-1 text-[11px] text-[#94A3B8] leading-relaxed">
                  Excludes Non-Commercial datasets and models (<span className="font-mono text-[#E1E2EB]">RAVDESS</span>,{" "}
                  <span className="font-mono text-[#E1E2EB]">Expresso</span>, <span className="font-mono text-[#E1E2EB]">NLLB-200</span>,{" "}
                  <span className="font-mono text-[#E1E2EB]">Edge-TTS</span>) across Translation, Artist Bank, and Stage 6 TTS.
                </p>
              </div>
              <button
                type="button"
                role="switch"
                aria-checked={commercialSafeOnly}
                onClick={() => setCommercialSafeOnly((prev) => !prev)}
                className={cn(
                  "shrink-0 rounded-[4px] border px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-[0.04em] transition-colors cursor-pointer",
                  commercialSafeOnly
                    ? "border-[#10B981]/60 bg-[#10B981]/20 text-[#4EDEA3]"
                    : "border-[#242933] bg-[#181C24] text-[#94A3B8] hover:text-[#E1E2EB]"
                )}
              >
                {commercialSafeOnly ? "Safe Only: ON" : "Safe Only: OFF"}
              </button>
            </div>
          </section>

          {/* Free Kaggle / Colab T4 Worker Section */}
          <section className="rounded-[4px] border border-[#242933] bg-[#0B0D10] p-3 space-y-2.5">
            <div className="flex items-center gap-2">
              <Cloud className="h-3.5 w-3.5 text-[#4CD7F6]" />
              <h3 className="text-[11px] font-semibold uppercase tracking-[0.04em] text-[#E1E2EB]">
                Free Kaggle / Colab T4 GPU Worker URL (Optional)
              </h3>
            </div>
            <p className="text-[11px] text-[#94A3B8]">
              Connects to <span className="font-mono text-[#E1E2EB]">notebooks/dubforge_t4_worker.ipynb</span> for
              high-throughput cloud GPU lip-syncing. Active-mouth face crops only; non-speaking frames remain native 4K{" "}
              <span className="font-mono text-[#4EDEA3]">-c:v copy</span>.
            </p>

            <div className="flex items-center gap-2">
              <input
                type="url"
                value={workerInput}
                onChange={(e) => setWorkerInput(e.target.value)}
                placeholder="https://your-worker.trycloudflare.com"
                className="h-7 flex-1 rounded-[4px] border border-[#242933] bg-[#13171E] px-2.5 font-mono text-[11px] text-[#E1E2EB] placeholder:text-[#64748B] focus:border-[#06B6D4] focus:outline-none"
              />
              <Button
                size="sm"
                variant="secondary"
                disabled={testingWorker}
                onClick={() => void handleTestWorker()}
              >
                {testingWorker ? (
                  <Loader2 className="h-3 w-3 animate-spin text-[#4CD7F6]" />
                ) : (
                  <Cloud className="h-3 w-3 text-[#4CD7F6]" />
                )}
                {testingWorker ? "Probing..." : "Test Worker"}
              </Button>
            </div>

            {workerStatus && (
              <div
                className={cn(
                  "flex items-center gap-1.5 font-mono text-[10px]",
                  workerStatus.ok ? "text-[#4EDEA3]" : "text-[#FFB95F]"
                )}
              >
                {workerStatus.ok ? (
                  <CheckCircle2 className="h-3 w-3 shrink-0" />
                ) : (
                  <XCircle className="h-3 w-3 shrink-0" />
                )}
                <span className="truncate">{workerStatus.msg}</span>
              </div>
            )}
          </section>

          {saveError && (
            <div className="rounded-[4px] border border-[#EF4444]/40 bg-[#EF4444]/15 px-3 py-1.5 font-mono text-[11px] text-[#FFB4AB]">
              {saveError}
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-[#242933] bg-[#181C24] px-4 py-2.5">
          <span className="font-mono text-[10px] text-[#64748B]">
            {sidecarOnline ? "Persists locally to workspace/settings.json" : "Sidecar offline — worker URL applies locally"}
          </span>
          <div className="flex items-center gap-2">
            <Button size="sm" variant="outline" onClick={onClose}>
              Cancel
            </Button>
            <Button size="sm" variant="default" disabled={saving} onClick={() => void handleSave()}>
              {saving ? "Saving..." : "Save Settings"}
            </Button>
          </div>
        </div>
      </div>
    </div>
  );
}
