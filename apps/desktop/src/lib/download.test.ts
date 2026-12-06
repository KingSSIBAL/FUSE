import { describe, it, expect, vi, afterEach } from 'vitest';
import { downloadBlob } from './download';

describe('downloadBlob (F-037)', () => {
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it('creates an object URL, triggers anchor download, and revokes URL after 1s', () => {
    vi.useFakeTimers();
    const createSpy = vi.fn(() => 'blob:http://localhost/test-dl');
    const revokeSpy = vi.fn();
    const origCreate = URL.createObjectURL;
    const origRevoke = URL.revokeObjectURL;
    Object.defineProperty(URL, 'createObjectURL', { value: createSpy, configurable: true });
    Object.defineProperty(URL, 'revokeObjectURL', { value: revokeSpy, configurable: true });

    const clickSpy = vi.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
    try {
      const ok = downloadBlob('col1,col2\na,b\n', 'report.csv', 'text/csv;charset=utf-8');
      expect(ok).toBe(true);
      expect(createSpy).toHaveBeenCalledTimes(1);
      expect(clickSpy).toHaveBeenCalledTimes(1);
      expect(revokeSpy).not.toHaveBeenCalled();

      vi.advanceTimersByTime(1000);
      expect(revokeSpy).toHaveBeenCalledWith('blob:http://localhost/test-dl');
    } finally {
      Object.defineProperty(URL, 'createObjectURL', { value: origCreate, configurable: true });
      Object.defineProperty(URL, 'revokeObjectURL', { value: origRevoke, configurable: true });
    }
  });

  it('returns false without throwing when URL.createObjectURL is unavailable', () => {
    const origCreate = URL.createObjectURL;
    Object.defineProperty(URL, 'createObjectURL', { value: undefined, configurable: true });
    try {
      expect(downloadBlob('hello', 'out.txt', 'text/plain')).toBe(false);
    } finally {
      Object.defineProperty(URL, 'createObjectURL', { value: origCreate, configurable: true });
    }
  });
});
