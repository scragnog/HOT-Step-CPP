import { useEffect } from 'react';
import { useLanguage } from '../../../skin-api';
import i18n from '../app/i18n/index.ts';

/** Follow the host language; the Tiers instance falls back to its English table. */
export function TiersLanguage() {
  const { code } = useLanguage();
  useEffect(() => { void i18n.changeLanguage(code); }, [code]);
  return null;
}
