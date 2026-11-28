import React from 'react';
import { Download, Palette } from 'lucide-react';
import { WhiteLabelBrandConfig, WorkbenchModule } from '../types';

interface TopBarProps {
  brand: WhiteLabelBrandConfig;
  activeModule: WorkbenchModule;
  onSelectModule: (mod: WorkbenchModule) => void;
  onOpenBrandModal: () => void;
  onExportBundle: () => void;
}

const NAV_ITEMS: Array<{ id: WorkbenchModule; label: string }> = [
  { id: 'voice_edad', label: 'Voice Studio' },
  { id: 'eval_w1', label: 'Eval Harness' },
  { id: 'redteam_audit', label: 'Red-Team Audit' },
  { id: 'grpo_w2', label: 'GRPO Judge' },
  { id: 'voice_w3', label: 'Voice & Sim' },
  { id: 'pretrain_w4', label: 'Pretrain Lab' },
  { id: 'code_studio', label: 'Code Studio' },
];

export const TopBar: React.FC<TopBarProps> = ({
  brand,
  activeModule,
  onSelectModule,
  onOpenBrandModal,
  onExportBundle,
}) => {
  return (
    <header className="sticky top-0 z-30 border-b border-[#EBE2D6]/[0.11] bg-[#13110F]/92 backdrop-blur-md">
      <div className="mx-auto flex h-[60px] max-w-[1600px] items-center justify-between gap-6 px-6">
        {/* Zone 1: White-Label Wordmark */}
        <button
          type="button"
          onClick={() => onSelectModule('voice_edad')}
          className="inline-flex items-baseline gap-2 whitespace-nowrap shrink-0 cursor-pointer group"
        >
          <span className="font-display text-[17px] font-semibold tracking-tight text-[#F5F1EA] group-hover:opacity-90 transition-opacity">
            {brand.companyName}
          </span>
          <span className="text-xs font-medium studio-accent-text">
            {brand.agentProductName}
          </span>
        </button>

        {/* Zone 2: Primary module navigation */}
        <nav className="hidden lg:flex items-center gap-1" aria-label="Primary modules">
          {NAV_ITEMS.map((item) => {
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectModule(item.id)}
                className={`relative rounded-lg px-3 py-2 text-[13px] font-medium whitespace-nowrap shrink-0 transition-colors duration-150 cursor-pointer ${
                  active
                    ? 'bg-[#26221E] studio-accent-text'
                    : 'text-[#A8A095] hover:bg-[#1C1916] hover:text-[#F5F1EA]'
                }`}
              >
                {item.label}
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-3 -bottom-[11px] h-[2px] rounded-full studio-accent-bg"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: White-label brand & export controls */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={onOpenBrandModal}
            className="inline-flex items-center gap-1.5 rounded-lg border border-[#EBE2D6]/[0.14] bg-[#1C1916] px-3 py-1.5 text-xs font-medium text-[#E5DDD2] hover:bg-[#26221E] transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Palette className="h-3.5 w-3.5 studio-accent-text" aria-hidden="true" />
            <span>Brand</span>
          </button>

          <button
            type="button"
            onClick={onExportBundle}
            className="inline-flex items-center gap-1.5 rounded-lg studio-accent-bg px-3.5 py-1.5 text-xs font-semibold shadow-sm transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export JSONL</span>
          </button>
        </div>
      </div>

      {/* Compact mobile/tablet horizontal nav */}
      <nav
        className="flex lg:hidden items-center gap-2 overflow-x-auto border-t border-[#EBE2D6]/[0.1] bg-[#13110F] px-4 py-2"
        aria-label="Mobile modules"
      >
        {NAV_ITEMS.map((item) => {
          const active = activeModule === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectModule(item.id)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium whitespace-nowrap shrink-0 ${
                active ? 'bg-[#26221E] studio-accent-text' : 'text-[#A8A095]'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
};
