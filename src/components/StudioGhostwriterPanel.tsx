import React, { useEffect, useState } from 'react';
import { Check, Cpu, ExternalLink, Link2, Palette, RotateCcw, Sparkles, Wand2, X } from 'lucide-react';
import {
  DEFAULT_WHITE_LABEL_BRAND,
  GHOSTWRITER_SAMPLE_SOPS,
} from '../data/studioQaData';
import {
  VoiceSkillId,
  VoiceVerticalSpec,
  WhiteLabelAccentPreset,
  WhiteLabelBrandConfig,
} from '../types';

interface ModalModelOption {
  id: string;
  label: string;
  gpu: string;
}

interface ManagedEndpointPreset {
  id: string;
  label: string;
}

interface StudioGhostwriterPanelProps {
  brand: WhiteLabelBrandConfig;
  onAgentGenerated: (
    spec: VoiceVerticalSpec,
    recommendedSkills: VoiceSkillId[],
    rationale: string
  ) => void;
  onNotify: (msg: string) => void;
}

const DEFAULT_MANAGED_PRESETS: ManagedEndpointPreset[] = [
  { id: 'zai-org/GLM-5.3-Flash', label: 'zai-org/GLM-5.3-Flash (321B MoE · 18B active FP8)' },
  { id: 'zai-org/GLM-4.7-Flash', label: 'zai-org/GLM-4.7-Flash' },
  { id: 'moonshotai/Kimi-K2-Instruct', label: 'moonshotai/Kimi-K2-Instruct' },
];

export const StudioGhostwriterPanel: React.FC<StudioGhostwriterPanelProps> = ({
  brand,
  onAgentGenerated,
  onNotify,
}) => {
  const [sopText, setSopText] = useState<string>(GHOSTWRITER_SAMPLE_SOPS[0].sopText);
  const [agentNameHint, setAgentNameHint] = useState<string>('');
  const [isGenerating, setIsGenerating] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lastRationale, setLastRationale] = useState<string | null>(null);

  // Deployed Modal LLM state (Self-hosted 1x L40S vs Modal Managed Endpoint e.g. GLM-5.3-Flash)
  const [endpointMode, setEndpointMode] = useState<'self_hosted_vllm' | 'managed_endpoint'>('self_hosted_vllm');
  const [activeMode, setActiveMode] = useState<'self_hosted_vllm' | 'managed_endpoint'>('self_hosted_vllm');
  const [modalDeployed, setModalDeployed] = useState<boolean>(false);
  const [modalEndpointUrl, setModalEndpointUrl] = useState<string | null>(null);
  const [selectedModelId, setSelectedModelId] = useState<string>('zai-org/GLM-4-9B-0414');
  const [activeModelId, setActiveModelId] = useState<string>('zai-org/GLM-4-9B-0414');
  const [availableModels, setAvailableModels] = useState<ModalModelOption[]>([
    { id: 'zai-org/GLM-4-9B-0414', label: 'GLM-4-9B-0414 (Z.ai · 1x L40S)', gpu: 'L40S,A100-80GB,H100' },
    { id: 'Qwen/Qwen3-8B', label: 'Qwen3-8B (Alibaba · 1x L40S)', gpu: 'L40S,A100-80GB,H100' },
    { id: 'Qwen/Qwen3-4B', label: 'Qwen3-4B (Cached Fast · 1x L40S)', gpu: 'L40S,A10G,L4' },
    { id: 'moonshotai/Kimi-VL-A3B-Instruct', label: 'Kimi-VL-A3B-Instruct (Moonshot · 1x L40S)', gpu: 'L40S,A100-80GB,H100' },
  ]);
  const [managedPresets, setManagedPresets] = useState<ManagedEndpointPreset[]>(DEFAULT_MANAGED_PRESETS);
  const [discoveredEndpoints, setDiscoveredEndpoints] = useState<
    Array<{
      name?: string;
      endpoint_id?: string;
      status?: string;
      info?: {
        service_url?: string;
        model_name?: string;
        repo_id?: string;
        status?: string;
      };
    }>
  >([]);
  const [managedUrlInput, setManagedUrlInput] = useState<string>('');
  const [managedModelInput, setManagedModelInput] = useState<string>('zai-org/GLM-5.3-Flash');
  const [managedStatusNote, setManagedStatusNote] = useState<string | null>(null);
  const [isDeployingModal, setIsDeployingModal] = useState<boolean>(false);
  const [isConnectingManaged, setIsConnectingManaged] = useState<boolean>(false);
  const [isRefreshingStatus, setIsRefreshingStatus] = useState<boolean>(false);

  const refreshModalStatus = async () => {
    setIsRefreshingStatus(true);
    try {
      const r = await fetch('/api/studio/modal-llm/status');
      if (!r.ok) return;
      const data = await r.json();
      setModalDeployed(Boolean(data.deployed));
      setModalEndpointUrl(data.endpointUrl || null);
      const mode = data.mode === 'managed_endpoint' ? 'managed_endpoint' : 'self_hosted_vllm';
      setActiveMode(mode);
      setEndpointMode(mode);
      if (data.customEndpointUrl) {
        setManagedUrlInput(data.customEndpointUrl);
      }
      if (data.modelId) {
        setActiveModelId(data.modelId);
        if (mode === 'managed_endpoint') {
          setManagedModelInput(data.modelId);
        } else {
          setSelectedModelId(data.modelId);
        }
      }
      if (Array.isArray(data.availableModels) && data.availableModels.length > 0) {
        setAvailableModels(data.availableModels);
      }
      if (Array.isArray(data.managedEndpointPresets) && data.managedEndpointPresets.length > 0) {
        setManagedPresets(data.managedEndpointPresets);
      }
      if (Array.isArray(data.managedEndpoints)) {
        setDiscoveredEndpoints(data.managedEndpoints);
      }
    } catch {
      // ignore transient status errors
    } finally {
      setIsRefreshingStatus(false);
    }
  };

  useEffect(() => {
    refreshModalStatus();
  }, []);

  const handleDeployModel = async () => {
    if (isDeployingModal) return;
    setIsDeployingModal(true);
    setErrorMsg(null);
    setManagedStatusNote(null);
    try {
      const modelOpt = availableModels.find((m) => m.id === selectedModelId);
      const resp = await fetch('/api/studio/modal-llm/deploy', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          modelId: selectedModelId,
          gpu: modelOpt?.gpu || 'L40S,A100-80GB,H100',
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error || 'Failed to deploy Modal endpoint.');
      }
      setModalDeployed(true);
      setActiveMode('self_hosted_vllm');
      setEndpointMode('self_hosted_vllm');
      setModalEndpointUrl(data.endpointUrl || null);
      setActiveModelId(data.modelId || selectedModelId);
      onNotify(`Deployed ${data.modelId || selectedModelId} on Modal GPU`);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to deploy Modal Studio LLM.');
    } finally {
      setIsDeployingModal(false);
    }
  };

  const handleConnectManagedEndpoint = async () => {
    if (isConnectingManaged) return;
    const trimmedUrl = managedUrlInput.trim();
    if (!trimmedUrl) {
      setErrorMsg('Paste your HTTPS Modal Managed Endpoint URL from modal.com/endpoints first.');
      return;
    }
    setIsConnectingManaged(true);
    setErrorMsg(null);
    setManagedStatusNote(null);
    try {
      const resp = await fetch('/api/studio/modal-llm/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          endpointUrl: trimmedUrl,
          modelId: managedModelInput.trim() || 'zai-org/GLM-5.3-Flash',
        }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error || 'Failed to connect Modal Managed Endpoint.');
      }
      setModalDeployed(true);
      setActiveMode('managed_endpoint');
      setEndpointMode('managed_endpoint');
      setModalEndpointUrl(data.endpointUrl || trimmedUrl);
      const resolvedModel = data.modelId || managedModelInput;
      setActiveModelId(resolvedModel);
      setManagedModelInput(resolvedModel);
      setManagedStatusNote(data.note || 'Connected');
      onNotify(`Connected Modal Managed Endpoint (${resolvedModel})`);
      refreshModalStatus();
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to connect Modal Managed Endpoint.');
    } finally {
      setIsConnectingManaged(false);
    }
  };

  const handleSwitchBackToSelfHosted = async () => {
    if (isConnectingManaged) return;
    setIsConnectingManaged(true);
    setErrorMsg(null);
    setManagedStatusNote(null);
    try {
      const resp = await fetch('/api/studio/modal-llm/connect', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clear: true }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data?.error || 'Failed to switch back to self-hosted Modal GPU.');
      }
      setActiveMode('self_hosted_vllm');
      setEndpointMode('self_hosted_vllm');
      setModalEndpointUrl(data.endpointUrl || null);
      setModalDeployed(Boolean(data.endpointUrl));
      if (data.modelId) {
        setActiveModelId(data.modelId);
        setSelectedModelId(data.modelId);
      }
      onNotify(`Switched Ghostwriter back to self-hosted ${data.modelId || selectedModelId}`);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to switch back to self-hosted endpoint.');
    } finally {
      setIsConnectingManaged(false);
    }
  };

  const handleGenerate = async () => {
    const trimmed = sopText.trim();
    if (!trimmed || isGenerating) return;
    setIsGenerating(true);
    setErrorMsg(null);
    setLastRationale(null);
    try {
      const resp = await fetch('/api/studio/ghostwriter/generate-fsm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          sopText: agentNameHint.trim()
            ? `Agent Name: ${agentNameHint.trim()}\n\n${trimmed}`
            : trimmed,
          companyName: brand.companyName,
          agentProductName: brand.agentProductName,
          backend: 'modal',
        }),
      });
      const raw = await resp.text();
      let data: any;
      try {
        data = JSON.parse(raw);
      } catch {
        throw new Error(`Server HTTP ${resp.status} returned non-JSON response.`);
      }
      if (!resp.ok) {
        throw new Error(data?.error || 'Ghostwriter failed to synthesize FSM agent.');
      }
      const spec = data?.agent || data?.agentSpec;
      if (!spec || !Array.isArray(spec.states)) {
        throw new Error('Ghostwriter returned an incomplete FSM agent specification.');
      }
      const recommended = Array.isArray(data.recommendedSkillIds || data.recommendedSkills)
        ? ((data.recommendedSkillIds || data.recommendedSkills) as VoiceSkillId[])
        : ([
            'spoken_date_mmddyyyy',
            'prior_turn_memory_ack',
            'turn_action_4way',
            'empathetic_probing',
          ] as VoiceSkillId[]);
      const rationale = `Synthesized ${spec.states.length}-state FSM "${spec.name}" (${spec.regulation}) via ${data.modelUsed || activeModelId}. Recommended ${recommended.length} skills.`;
      setLastRationale(rationale);
      setModalDeployed(true);
      onAgentGenerated(spec as VoiceVerticalSpec, recommended, rationale);
      onNotify(`Ghostwriter built "${spec.shortName}" (${spec.states.length} FSM states)`);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Unable to synthesize FSM agent from SOP.');
    } finally {
      setIsGenerating(false);
    }
  };

  return (
    <section className="rounded-lg border border-[#EBE2D6]/[0.11] bg-[#1C1916] overflow-hidden">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2">
            <Wand2 className="h-4 w-4 studio-accent-text shrink-0" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#F5F1EA]">
              {brand.agentProductName} Ghostwriter — SOP to 5-State Voice FSM Builder
            </h2>
          </div>
          <p className="text-xs text-[#A8A095]">
            Runs on Modal GPU vLLM (GLM-4-9B live on 1x L40S) or any Modal Managed Endpoint (GLM-5.3-Flash / Kimi-K2).
          </p>
        </div>
        <button
          type="button"
          disabled={isGenerating || !sopText.trim()}
          onClick={handleGenerate}
          className="inline-flex items-center justify-center gap-2 rounded-lg studio-accent-bg px-4 py-2 text-xs font-semibold transition-colors disabled:opacity-50 whitespace-nowrap shrink-0 cursor-pointer"
        >
          <Sparkles className="h-3.5 w-3.5" aria-hidden="true" />
          <span>
            {isGenerating ? 'Synthesizing on Modal...' : 'Generate FSM Agent'}
          </span>
        </button>
      </div>

      {/* Modal Deployed LLM & Managed Endpoint Bar */}
      <div className="border-b border-[#EBE2D6]/[0.08] bg-[#100E0C] px-5 py-3 text-xs space-y-2.5">
        <div className="flex flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2 text-[#A8A095]">
            <Cpu className="h-3.5 w-3.5 studio-accent-text shrink-0" aria-hidden="true" />
            <span className="font-medium text-[#E5DDD2]">Active Backend:</span>
            <span className={`font-mono ${modalDeployed ? 'text-emerald-300' : 'text-amber-300'}`}>
              {modalDeployed
                ? `${activeMode === 'managed_endpoint' ? 'MANAGED' : '1x L40S'} · ${activeModelId}`
                : 'NOT DEPLOYED'}
            </span>
            {modalEndpointUrl && (
              <>
                <span aria-hidden="true">·</span>
                <span className="font-mono text-[11px] text-[#787168] truncate max-w-[280px]">
                  {modalEndpointUrl}
                </span>
              </>
            )}
          </div>

          <div className="inline-flex rounded-md border border-[#EBE2D6]/[0.12] bg-[#1C1916] p-0.5 shrink-0 self-start lg:self-auto">
            <button
              type="button"
              onClick={() => setEndpointMode('self_hosted_vllm')}
              className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                endpointMode === 'self_hosted_vllm'
                  ? 'bg-[#26221E] text-[#F5F1EA]'
                  : 'text-[#A8A095] hover:text-[#E5DDD2]'
              }`}
            >
              Self-Hosted 1x L40S
            </button>
            <button
              type="button"
              onClick={() => setEndpointMode('managed_endpoint')}
              className={`rounded px-2.5 py-1 text-[11px] font-medium transition-colors cursor-pointer ${
                endpointMode === 'managed_endpoint'
                  ? 'bg-[#26221E] text-[#F5F1EA]'
                  : 'text-[#A8A095] hover:text-[#E5DDD2]'
              }`}
            >
              Modal Managed (GLM-5.3-Flash / Kimi)
            </button>
          </div>
        </div>

        {endpointMode === 'self_hosted_vllm' ? (
          <div className="flex flex-wrap items-center justify-between gap-2 pt-1 border-t border-[#EBE2D6]/[0.06]">
            <span className="text-[11px] text-[#A8A095]">
              Single-GPU vLLM app (<span className="font-mono text-[#D6CEC2]">studio-llm-vllm</span>) — instant cold start with cached HuggingFace volume.
            </span>
            <div className="flex flex-wrap items-center gap-2 shrink-0">
              <select
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
                aria-label="Select self-hosted Modal LLM model"
                className="rounded-md border border-[#EBE2D6]/[0.14] bg-[#1C1916] px-2.5 py-1 text-xs text-[#F5F1EA]"
              >
                {availableModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.label}
                  </option>
                ))}
              </select>
              {activeMode === 'managed_endpoint' && (
                <button
                  type="button"
                  disabled={isConnectingManaged}
                  onClick={handleSwitchBackToSelfHosted}
                  className="rounded-md border border-[#EBE2D6]/[0.16] bg-[#1C1916] px-3 py-1 text-xs font-medium text-[#E5DDD2] hover:bg-[#26221E] disabled:opacity-50 whitespace-nowrap cursor-pointer"
                >
                  Use L40S
                </button>
              )}
              <button
                type="button"
                disabled={isDeployingModal}
                onClick={handleDeployModel}
                className="rounded-md border border-[#EBE2D6]/[0.16] bg-[#1C1916] px-3 py-1 text-xs font-medium text-[#E5DDD2] hover:bg-[#26221E] disabled:opacity-50 whitespace-nowrap cursor-pointer"
              >
                {isDeployingModal
                  ? 'Deploying to Modal...'
                  : modalDeployed && activeMode === 'self_hosted_vllm' && selectedModelId === activeModelId
                  ? 'Redeploy Endpoint'
                  : 'Deploy / Switch Model'}
              </button>
            </div>
          </div>
        ) : (
          <div className="space-y-2 pt-1.5 border-t border-[#EBE2D6]/[0.06]">
            {discoveredEndpoints.length > 0 && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#EBE2D6]/[0.08] bg-[#1C1916]/70 px-3 py-1.5">
                <div className="flex flex-wrap items-center gap-2 text-[11px]">
                  <span className="text-[#A8A095]">Workspace Endpoints:</span>
                  {discoveredEndpoints.map((ep) => {
                    const epStatus = (ep.info?.status || ep.status || 'unknown').toLowerCase();
                    const epUrl = ep.info?.service_url || '';
                    const epModel = ep.info?.model_name || ep.name || 'zai-org/GLM-5.3-Flash';
                    const epRepo = ep.info?.repo_id || '';
                    const isLive = epStatus === 'live';
                    return (
                      <button
                        key={ep.endpoint_id || ep.name}
                        type="button"
                        onClick={() => {
                          if (epUrl) setManagedUrlInput(epUrl);
                          if (epModel) setManagedModelInput(epModel);
                        }}
                        className="inline-flex items-center gap-1.5 rounded border border-[#EBE2D6]/[0.12] bg-[#100E0C] px-2 py-0.5 text-[11px] text-[#E5DDD2] hover:border-[#E0A23B]/45 cursor-pointer"
                      >
                        <span className="font-mono font-medium">{ep.name || ep.endpoint_id}</span>
                        {epRepo && <span className="text-[#A8A095]">· {epRepo}</span>}
                        <span className={isLive ? 'text-emerald-300 font-mono' : 'text-amber-300 font-mono'}>
                          [{epStatus.toUpperCase()}]
                        </span>
                      </button>
                    );
                  })}
                </div>
                <button
                  type="button"
                  disabled={isRefreshingStatus}
                  onClick={refreshModalStatus}
                  className="text-[11px] studio-accent-text hover:underline disabled:opacity-50 cursor-pointer"
                >
                  {isRefreshingStatus ? 'Checking...' : 'Refresh Status'}
                </button>
              </div>
            )}
            <div className="flex flex-col gap-2 xl:flex-row xl:items-center">
              <div className="flex-1 flex items-center gap-2">
                <Link2 className="h-3.5 w-3.5 text-[#A8A095] shrink-0" aria-hidden="true" />
                <input
                  type="url"
                  value={managedUrlInput}
                  onChange={(e) => setManagedUrlInput(e.target.value)}
                  placeholder="https://bytebyte1001--ep-fineval-server.us-west.modal.direct"
                  aria-label="Modal Managed Endpoint HTTPS URL"
                  className="w-full rounded-md border border-[#EBE2D6]/[0.14] bg-[#1C1916] px-2.5 py-1 text-xs font-mono text-[#F5F1EA] placeholder:text-[#787168]"
                />
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <select
                  value={
                    managedPresets.some((p) => p.id === managedModelInput)
                      ? managedModelInput
                      : '__custom__'
                  }
                  onChange={(e) => {
                    if (e.target.value !== '__custom__') {
                      setManagedModelInput(e.target.value);
                    }
                  }}
                  aria-label="Select Modal Managed Endpoint model preset"
                  className="rounded-md border border-[#EBE2D6]/[0.14] bg-[#1C1916] px-2.5 py-1 text-xs text-[#F5F1EA]"
                >
                  {managedPresets.map((preset) => (
                    <option key={preset.id} value={preset.id}>
                      {preset.label}
                    </option>
                  ))}
                  <option value="__custom__">Custom Model ID</option>
                </select>
                <input
                  type="text"
                  value={managedModelInput}
                  onChange={(e) => setManagedModelInput(e.target.value)}
                  placeholder="zai-org/GLM-5.3-Flash"
                  aria-label="Model ID served by endpoint"
                  className="w-44 rounded-md border border-[#EBE2D6]/[0.14] bg-[#1C1916] px-2.5 py-1 text-xs font-mono text-[#F5F1EA] placeholder:text-[#787168]"
                />
                <button
                  type="button"
                  disabled={isConnectingManaged || !managedUrlInput.trim()}
                  onClick={handleConnectManagedEndpoint}
                  className="rounded-md studio-accent-bg px-3 py-1 text-xs font-semibold disabled:opacity-50 whitespace-nowrap cursor-pointer"
                >
                  {isConnectingManaged ? 'Connecting...' : 'Connect Endpoint'}
                </button>
                {activeMode === 'managed_endpoint' && (
                  <button
                    type="button"
                    disabled={isConnectingManaged}
                    onClick={handleSwitchBackToSelfHosted}
                    className="rounded-md border border-[#EBE2D6]/[0.16] bg-[#1C1916] px-2.5 py-1 text-xs font-medium text-[#A8A095] hover:text-[#F5F1EA] hover:bg-[#26221E] whitespace-nowrap cursor-pointer"
                  >
                    Switch to L40S
                  </button>
                )}
              </div>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#A8A095]">
              <span>
                Proxy Auth (<span className="font-mono text-[#D6CEC2]">wk-/ws-</span>) is auto-managed server-side. Create or monitor endpoints at{' '}
                <a
                  href="https://modal.com/endpoints/bytebyte1001/main/create"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1 studio-accent-text hover:underline"
                >
                  <span>Modal Managed Endpoints</span>
                  <ExternalLink className="h-3 w-3" aria-hidden="true" />
                </a>
                .
              </span>
              {managedStatusNote && (
                <span
                  className={`font-mono ${
                    /Live|200 OK/i.test(managedStatusNote) ? 'text-emerald-300' : 'text-amber-300'
                  }`}
                >
                  {managedStatusNote}
                </span>
              )}
            </div>
          </div>
        )}
      </div>

      <div className="p-5 space-y-4">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-[#A8A095]">Starter SOP Briefs:</span>
            {GHOSTWRITER_SAMPLE_SOPS.map((sample) => (
              <button
                key={sample.id}
                type="button"
                onClick={() => {
                  setSopText(sample.sopText);
                  setAgentNameHint(sample.label);
                  setErrorMsg(null);
                }}
                className="rounded-md border border-[#EBE2D6]/[0.12] bg-[#100E0C] px-2.5 py-1.5 text-xs text-[#E5DDD2] hover:border-[#E0A23B]/45 hover:text-[#F5F1EA] transition-colors cursor-pointer"
              >
                {sample.label}
              </button>
            ))}
          </div>

          <input
            type="text"
            value={agentNameHint}
            onChange={(e) => setAgentNameHint(e.target.value)}
            placeholder="Optional custom agent title..."
            className="w-full lg:w-64 rounded-md border border-[#EBE2D6]/[0.12] bg-[#100E0C] px-3 py-1.5 text-xs text-[#F5F1EA] placeholder:text-[#787168]"
          />
        </div>

        <textarea
          rows={4}
          value={sopText}
          onChange={(e) => setSopText(e.target.value)}
          placeholder="Describe your voice agent's brand persona, KYC verification rules, tools, disclosures, and edge-case policies..."
          className="w-full rounded-lg border border-[#EBE2D6]/[0.12] bg-[#100E0C] p-3.5 text-xs text-[#F5F1EA] placeholder:text-[#787168] leading-relaxed resize-y"
        />

        {errorMsg && (
          <div className="rounded-md border border-rose-400/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
            {errorMsg}
          </div>
        )}

        {lastRationale && (
          <div className="rounded-md border border-emerald-400/25 bg-emerald-500/[0.08] px-3.5 py-2.5 text-xs text-emerald-200 flex items-start gap-2">
            <Check className="h-3.5 w-3.5 text-emerald-300 shrink-0 mt-0.5" aria-hidden="true" />
            <span>{lastRationale}</span>
          </div>
        )}
      </div>
    </section>
  );
};

interface WhiteLabelBrandModalProps {
  brand: WhiteLabelBrandConfig;
  onChangeBrand: (next: WhiteLabelBrandConfig) => void;
  onClose: () => void;
}

const ACCENT_OPTIONS: Array<{
  id: WhiteLabelAccentPreset;
  label: string;
  swatchHex: string;
  note: string;
}> = [
  { id: 'gold', label: 'Burnished Gold', swatchHex: '#E0A23B', note: 'Warm amber studio' },
  { id: 'copper', label: 'Warm Copper', swatchHex: '#DC7C4A', note: 'Terracotta editorial' },
  { id: 'sage', label: 'Mineral Sage', swatchHex: '#6EA884', note: 'Muted botanical' },
];

export const WhiteLabelBrandModal: React.FC<WhiteLabelBrandModalProps> = ({
  brand,
  onChangeBrand,
  onClose,
}) => {
  const [companyName, setCompanyName] = useState(brand.companyName);
  const [agentProductName, setAgentProductName] = useState(brand.agentProductName);
  const [accentPreset, setAccentPreset] = useState<WhiteLabelAccentPreset>(
    brand.accentPreset
  );

  const handleApply = (e: React.FormEvent) => {
    e.preventDefault();
    onChangeBrand({
      companyName: companyName.trim() || DEFAULT_WHITE_LABEL_BRAND.companyName,
      agentProductName:
        agentProductName.trim() || DEFAULT_WHITE_LABEL_BRAND.agentProductName,
      accentPreset,
    });
    onClose();
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 backdrop-blur-sm p-4"
      role="dialog"
      aria-modal="true"
      aria-label="White-Label Brand Customizer"
    >
      <div className="w-full max-w-md rounded-xl border border-[#EBE2D6]/[0.14] bg-[#1C1916] shadow-2xl overflow-hidden">
        <div className="flex items-center justify-between border-b border-[#EBE2D6]/[0.11] px-5 py-4">
          <div className="flex items-center gap-2">
            <Palette className="h-4 w-4 studio-accent-text" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-[#F5F1EA]">
              White-Label Brand Customizer
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close brand customizer"
            className="rounded-md p-1 text-[#A8A095] hover:bg-[#26221E] hover:text-[#F5F1EA] cursor-pointer"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleApply} className="p-5 space-y-4 text-xs">
          <p className="text-[#A8A095] leading-relaxed">
            Rebrand the studio header, Ghostwriter workspace, and exported FSM JSON bundles instantly for any client or tenant demo.
          </p>

          <div className="space-y-1.5">
            <label className="block font-medium text-[#E5DDD2]" htmlFor="wl-company">
              Company / Tenant Name
            </label>
            <input
              id="wl-company"
              type="text"
              value={companyName}
              onChange={(e) => setCompanyName(e.target.value)}
              placeholder="e.g., Veridian Labs"
              className="w-full rounded-lg border border-[#EBE2D6]/[0.14] bg-[#100E0C] px-3 py-2 text-xs text-[#F5F1EA]"
            />
          </div>

          <div className="space-y-1.5">
            <label className="block font-medium text-[#E5DDD2]" htmlFor="wl-product">
              Voice Agent Product Name
            </label>
            <input
              id="wl-product"
              type="text"
              value={agentProductName}
              onChange={(e) => setAgentProductName(e.target.value)}
              placeholder="e.g., AuraAgent"
              className="w-full rounded-lg border border-[#EBE2D6]/[0.14] bg-[#100E0C] px-3 py-2 text-xs text-[#F5F1EA]"
            />
          </div>

          <div className="space-y-2">
            <span className="block font-medium text-[#E5DDD2]">Warm Accent Preset</span>
            <div className="grid grid-cols-3 gap-2">
              {ACCENT_OPTIONS.map((opt) => {
                const active = accentPreset === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setAccentPreset(opt.id)}
                    className={`rounded-lg border p-2.5 text-left transition-colors cursor-pointer ${
                      active
                        ? 'border-[#EBE2D6]/50 bg-[#26221E] text-[#F5F1EA]'
                        : 'border-[#EBE2D6]/[0.1] bg-[#100E0C] text-[#A8A095] hover:border-[#EBE2D6]/25'
                    }`}
                  >
                    <div className="flex items-center gap-2">
                      <span
                        className="h-3 w-3 rounded-full shrink-0"
                        style={{ backgroundColor: opt.swatchHex }}
                        aria-hidden="true"
                      />
                      <span className="font-medium truncate">{opt.label.split(' ')[1]}</span>
                    </div>
                    <div className="mt-1 text-[10px] text-[#A8A095] truncate">{opt.note}</div>
                  </button>
                );
              })}
            </div>
          </div>

          <div className="flex items-center justify-between pt-3 border-t border-[#EBE2D6]/[0.1]">
            <button
              type="button"
              onClick={() => {
                setCompanyName(DEFAULT_WHITE_LABEL_BRAND.companyName);
                setAgentProductName(DEFAULT_WHITE_LABEL_BRAND.agentProductName);
                setAccentPreset(DEFAULT_WHITE_LABEL_BRAND.accentPreset);
              }}
              className="inline-flex items-center gap-1.5 text-xs text-[#A8A095] hover:text-[#F5F1EA] cursor-pointer"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Reset Default</span>
            </button>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={onClose}
                className="rounded-lg border border-[#EBE2D6]/[0.12] px-3 py-1.5 text-xs text-[#D6CEC2] hover:bg-[#26221E] cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded-lg studio-accent-bg px-4 py-1.5 text-xs font-semibold cursor-pointer"
              >
                Apply Brand
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
};
