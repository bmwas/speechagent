import { useEffect, useState } from "react";
import { GENDERS_MINICPM, GENDERS_QWEN, stickerFor, type VoiceFamily, type VoiceGender, type VoiceInfo } from "./voices";

type Props = {
  voices: VoiceInfo[];
  selectedId: string;
  disabled: boolean;
  family: VoiceFamily;
  lastUsedName?: string;
  onSelect: (id: string) => void;
};

function sortVoices(list: VoiceInfo[]): VoiceInfo[] {
  return [...list].sort((a, b) => Number(b.featured) - Number(a.featured) || a.name.localeCompare(b.name));
}

export default function VoicePicker({
  voices,
  selectedId,
  disabled,
  family,
  lastUsedName,
  onSelect,
}: Props) {
  const defaultGender: VoiceGender = family === "qwen" ? "female" : "original";
  const [tab, setTab] = useState<VoiceGender>(defaultGender);
  const selected = voices.find((v) => v.id === selectedId);
  const gender: VoiceGender = tab;
  const visible = sortVoices(voices.filter((v) => v.gender === gender));
  const genders = family === "qwen" ? GENDERS_QWEN : GENDERS_MINICPM;
  const kicker = family === "qwen" ? "pick a built-in speaker" : "pick a speaking buddy";
  const boothTitle = family === "qwen" ? "Speaker" : "Voice closet";

  useEffect(() => {
    setTab(family === "qwen" ? "female" : "original");
  }, [family]);

  return (
    <section className="voice-booth" aria-labelledby="voice-booth-title">
      <div className="voice-booth-head">
        <div>
          <p className="voice-kicker">{kicker}</p>
          <h2 id="voice-booth-title">{boothTitle}</h2>
        </div>
        <p className="voice-selected" aria-live="polite">
          {selected ? (
            <>
              <span className="voice-sticker" aria-hidden="true">
                {stickerFor(selected)}
              </span>
              {selected.name} · {selected.blurb}
            </>
          ) : (
            <>
              Pick a voice
              {lastUsedName ? ` · last time: ${lastUsedName}` : ""}
            </>
          )}
        </p>
      </div>
      <div className="voice-tabs" role="tablist" aria-label="Voice gender">
        {genders.map((item) => {
          const active = item.id === gender;
          const first = sortVoices(voices.filter((v) => v.gender === item.id))[0];
          return (
            <button
              key={item.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={active ? "voice-tab on" : "voice-tab"}
              disabled={disabled || !first}
              onClick={() => setTab(item.id)}
            >
              <span>{item.label}</span>
              <small>{item.hint}</small>
            </button>
          );
        })}
      </div>
      <div className="voice-grid" role="listbox" aria-label={`${gender} voices`} aria-disabled={disabled}>
        {visible.map((voice) => {
          const on = voice.id === selectedId;
          return (
            <button
              key={voice.id}
              type="button"
              role="option"
              aria-selected={on}
              disabled={disabled}
              className={on ? "voice-card on" : "voice-card"}
              onClick={() => onSelect(voice.id)}
            >
              <span className="voice-sticker" aria-hidden="true">
                {stickerFor(voice)}
              </span>
              <span className="voice-name">
                {voice.name}
                {voice.featured ? <em>favorite</em> : null}
              </span>
              <span className="voice-blurb">{voice.blurb}</span>
            </button>
          );
        })}
      </div>
      {disabled ? (
        <p className="voice-lock">Voice is locked while you are connected. Disconnect to swap.</p>
      ) : null}
    </section>
  );
}
