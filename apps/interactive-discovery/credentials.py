"""Session credentials or explicit macOS Keychain access, without secret persistence in app files."""
from pathlib import Path
import os
import subprocess
import sys
from threading import RLock

from engine import load_json, write_json

ENV = {"openai":"OPENAI_API_KEY", "openrouter":"OPENROUTER_API_KEY"}
SERVICES = {"openai": ["SemanticFeatureDiscovery.openai", "openai.com", "openai"],
            "openrouter": ["SemanticFeatureDiscovery.openrouter", "openrouter.ai", "openrouter"]}


class CredentialStore:
    def __init__(self, root):
        self.path=Path(root)/"credential_sources.json"
        self.sources=load_json(self.path) if self.path.is_file() else {}
        self.explicit={}
        self.lock=RLock()

    def public(self):
        with self.lock:
            return {p:{"source":self.sources.get(p,{"source":"environment"})["source"],
                       "service":self.sources.get(p,{}).get("service",""),
                       "manual_available":p in self.explicit,"env_available":bool(os.getenv(v)),
                       "keychain_available":sys.platform=="darwin",
                       "services":SERVICES[p]} for p,v in ENV.items()}

    def configure(self, body):
        p=body.get("provider")
        source=body.get("source")
        if p not in ENV or source not in {"manual","keychain","environment"}:
            raise ValueError("Choose a supported provider and key source.")
        with self.lock:
            if body.get("clear"):
                self.explicit.pop(p,None)
            if source=="manual":
                supplied=body.get("key","")
                if not isinstance(supplied,str) or len(supplied)>1024 or any(c.isspace() for c in supplied):
                    raise ValueError("Invalid API key format.")
                if supplied:
                    self._check(p,supplied)
                    self.explicit[p]=supplied
                if p not in self.explicit and not body.get("clear"):
                    raise ValueError("Enter a key for this session.")
                if body.get("remember"):
                    if p not in self.explicit or sys.platform!="darwin":
                        raise ValueError("Saving a manual key requires macOS Keychain.")
                    try:
                        from keyring.backends.macOS import Keyring
                        Keyring().set_password(SERVICES[p][0],"local",self.explicit[p])
                    except Exception as exc:
                        raise ValueError("Could not save the key to macOS Keychain.") from exc
                    self.sources[p]={"source":"keychain","service":SERVICES[p][0]}
                    self.explicit.pop(p,None)
                else:
                    self.sources[p]={"source":"manual"}
            elif source=="keychain":
                service=body.get("service")
                if service not in SERVICES[p]:
                    raise ValueError("Select a listed Keychain service for this provider.")
                self.sources[p]={"source":"keychain","service":service}
                self.explicit.pop(p,None)
            else:
                self.sources[p]={"source":"environment"}
                self.explicit.pop(p,None)
            write_json(self.path,self.sources)
            return self.public()

    @staticmethod
    def _check(provider,key):
        if not key or (provider=="openrouter" and not key.startswith("sk-or-")) or (
            provider=="openai" and (key.startswith("sk-or-") or not key.startswith("sk-"))
        ):
            raise ValueError(f"No matching {provider} API key was found.")
        return key

    def key(self,p):
        if p=="ollama":
            return None
        with self.lock:
            choice=dict(self.sources.get(p,{"source":"environment"}))
            if choice["source"]=="manual":
                return self._check(p,self.explicit.get(p,""))
        if choice["source"]=="environment":
            return self._check(p,os.getenv(ENV[p],""))
        if sys.platform!="darwin":
            raise ValueError("Automatic key lookup is available on macOS only.")
        service=choice["service"]
        if service not in SERVICES[p]:
            raise ValueError("Invalid Keychain service.")
        args=["/usr/bin/security","find-generic-password","-s",service,"-w"]
        if service==SERVICES[p][0]:
            args.extend(["-a","local"])
        try:
            result=subprocess.run(args,timeout=30,capture_output=True,text=True,check=False)
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise ValueError("Keychain lookup did not finish. Check for a permission prompt.") from exc
        if result.returncode:
            raise ValueError(f"No accessible Keychain entry for {service}.")
        return self._check(p,result.stdout.strip())
