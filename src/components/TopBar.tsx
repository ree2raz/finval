import React from 'react';
import { Download } from 'lucide-react';
import { WorkbenchModule } from '../types';

interface TopBarProps {
  activeModule: WorkbenchModule;
  onSelectModule: (mod: WorkbenchModule) => void;
  onExportBundle: () => void;
}

const NAV_ITEMS: Array<{ id: WorkbenchModule; label: string }> = [
  { id: 'eval_w1', label: 'Eval Harness' },
  { id: 'redteam_audit', label: 'Red-Team Audit' },
  { id: 'grpo_w2', label: 'GRPO Judge' },
  { id: 'voice_w3', label: 'Voice & Sim' },
  { id: 'pretrain_w4', label: 'Pretrain Lab' },
  { id: 'code_studio', label: 'Code Studio' },
];

export const TopBar: React.FC<TopBarProps> = ({
  activeModule,
  onSelectModule,
  onExportBundle,
}) => {
  return (
    <header className="sticky top-0 z-30 border-b border-white/[0.08] bg-[#080B12]/90 backdrop-blur-md">
      <div className="mx-auto flex h-[60px] max-w-[1600px] items-center justify-between gap-6 px-6">
        {/* Zone 1: Wordmark */}
        <button
          type="button"
          onClick={() => onSelectModule('eval_w1')}
          className="text-[15px] font-semibold tracking-tight text-slate-100 whitespace-nowrap shrink-0 hover:text-cyan-300 transition-colors duration-150 cursor-pointer"
        >
          FinAgent Eval Lab
        </button>

        {/* Zone 2: Primary module tabs */}
        <nav className="hidden md:flex items-center gap-1" aria-label="Primary modules">
          {NAV_ITEMS.map((item) => {
            const active = activeModule === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectModule(item.id)}
                className={`relative rounded-lg px-3.5 py-2 text-[13px] font-medium whitespace-nowrap shrink-0 transition-all duration-150 cursor-pointer ${
                  active
                    ? 'bg-white/[0.06] text-cyan-300'
                    : 'text-slate-400 hover:bg-white/[0.03] hover:text-slate-100'
                }`}
              >
                {item.label}
                {active && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-3 -bottom-[11px] h-[2px] rounded-full bg-cyan-400"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Zone 3: Primary export action */}
        <div className="flex items-center shrink-0">
          <button
            type="button"
            onClick={onExportBundle}
            className="inline-flex items-center gap-2 rounded-lg bg-cyan-400 px-3.5 py-1.5 text-xs font-semibold text-slate-950 shadow-sm hover:bg-cyan-300 transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Download className="h-3.5 w-3.5" aria-hidden="true" />
            <span>Export JSONL</span>
          </button>
        </div>
      </div>

      {/* Compact mobile horizontal nav */}
      <nav
        className="flex md:hidden items-center gap-2 overflow-x-auto border-t border-white/[0.08] bg-[#080B12] px-4 py-2"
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
                active ? 'bg-white/[0.07] text-cyan-300' : 'text-slate-400'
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
