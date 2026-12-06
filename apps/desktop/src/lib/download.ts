export function downloadBlob(content: BlobPart, filename: string, mimeType: string): boolean {
  if (typeof URL.createObjectURL !== 'function' || typeof document === 'undefined') return false;
  const blob = new Blob([content], { type: mimeType });
  const objUrl = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = objUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => {
    if (typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(objUrl);
  }, 1000);
  return true;
}
