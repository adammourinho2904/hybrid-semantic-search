"""Store a Gemini key locally without echoing it or writing it to command history."""
from pathlib import Path
import getpass,json,os
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    key=getpass.getpass('Gemini API key (hidden): ').strip()
    if not key or '\n' in key or '\r' in key:raise SystemExit('No valid key entered.')
    path=ROOT/'.env.local'
    lines=path.read_text().splitlines() if path.exists() else []
    lines=[line for line in lines if not line.strip().startswith('GEMINI_API_KEY=')]
    lines.append('GEMINI_API_KEY='+json.dumps(key))
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o600)
    with os.fdopen(fd,'w') as stream:stream.write('\n'.join(lines)+'\n')
    os.chmod(path,0o600)
    print('Saved backend-only configuration. The app detects it on the next status check; no restart needed.')
