import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { invoke } from '@tauri-apps/api/core';
import { APP_LANGUAGES, AppLanguage, DICTIONARIES, Translations } from './translations';

export { APP_LANGUAGES };
export type { AppLanguage, Translations };

export const LANGUAGE_STORAGE_KEY = 'chess_snn_language';
export const DEFAULT_LANGUAGE: AppLanguage = 'en';

const isValidLanguage = (value: string | null): value is AppLanguage =>
  value === 'en' || value === 'ru' || value === 'uk';

/** Read saved language strictly; defaults to English (`'en'`) until explicitly changed. */
export const readInitialLanguage = (): AppLanguage => {
  try {
    const saved = window.localStorage.getItem(LANGUAGE_STORAGE_KEY);
    return isValidLanguage(saved) ? saved : DEFAULT_LANGUAGE;
  } catch {
    return DEFAULT_LANGUAGE;
  }
};

export const getLocaleForLanguage = (lang: AppLanguage): string =>
  APP_LANGUAGES.find((item) => item.id === lang)?.locale ?? 'en-US';

interface I18nContextValue {
  lang: AppLanguage;
  locale: string;
  setLang: (next: AppLanguage) => void;
  t: Translations;
}

const I18nContext = createContext<I18nContextValue>({
  lang: DEFAULT_LANGUAGE,
  locale: 'en-US',
  setLang: () => undefined,
  t: DICTIONARIES[DEFAULT_LANGUAGE],
});

export const I18nProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [lang, setLangState] = useState<AppLanguage>(readInitialLanguage);

  const syncSideEffects = useCallback((nextLang: AppLanguage) => {
    document.documentElement.lang = nextLang;
    invoke('set_app_language', { lang: nextLang }).catch(() => {
      // Safe no-op when running in browser preview without Tauri backend.
    });
  }, []);

  useEffect(() => {
    syncSideEffects(lang);
  }, [lang, syncSideEffects]);

  const setLang = useCallback(
    (next: AppLanguage) => {
      setLangState(next);
      try {
        window.localStorage.setItem(LANGUAGE_STORAGE_KEY, next);
      } catch {
        // Ignore storage errors (e.g., restricted environments)
      }
      syncSideEffects(next);
    },
    [syncSideEffects],
  );

  return (
    <I18nContext.Provider
      value={{
        lang,
        locale: getLocaleForLanguage(lang),
        setLang,
        t: DICTIONARIES[lang],
      }}
    >
      {children}
    </I18nContext.Provider>
  );
};

export const useI18n = (): I18nContextValue => useContext(I18nContext);
