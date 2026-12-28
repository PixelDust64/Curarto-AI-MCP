import React, { useState } from "react";
import { Lang, useI18n } from "../i18n";

interface Props {
  open: boolean;
  onAccept: () => void;
}

export const DisclaimerModal: React.FC<Props> = ({ open, onAccept }) => {
  const { t, lang, setLang } = useI18n();
  const [checked, setChecked] = useState(false);

  if (!open) return null;

  return (
    <div className="modal-backdrop">
      <div className="modal-card">
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
          <span className="badge needs_action">⚠ NOTICE</span>
          <select
            style={{ width: "auto", padding: "4px 8px", fontSize: 12 }}
            value={lang}
            onChange={(e) => setLang(e.target.value as Lang)}
          >
            <option value="en">EN</option>
            <option value="pt-BR">PT-BR</option>
          </select>
        </div>

        <h3 style={{ marginTop: 0, fontSize: 17 }}>{t("disc_title")}</h3>
        <p className="muted" style={{ fontSize: 13.5, color: "var(--text)", lineHeight: 1.55 }}>
          {t("disc_body")}
        </p>

        <label
          style={{
            display: "flex",
            gap: 10,
            alignItems: "center",
            padding: "10px 12px",
            borderRadius: 8,
            background: "var(--panel-alt)",
            border: "1px solid var(--border)",
            cursor: "pointer",
            margin: "14px 0",
          }}
        >
          <input
            type="checkbox"
            style={{ width: "auto" }}
            checked={checked}
            onChange={(e) => setChecked(e.target.checked)}
          />
          <span style={{ fontSize: 13 }}>{t("disc_checkbox")}</span>
        </label>

        <div className="row" style={{ justifyContent: "flex-end" }}>
          <button className="primary" disabled={!checked} onClick={onAccept}>
            {t("disc_accept_btn")}
          </button>
        </div>
      </div>
    </div>
  );
};
