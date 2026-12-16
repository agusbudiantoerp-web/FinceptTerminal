import pytest
import ai_provider_gateway as gateway

class FakeResponse:
    def __init__(self,status_code=200,payload=None,text=""):
        self.status_code=status_code
        self._payload=payload or {}
        self.text=text
    def json(self): return self._payload

def test_groq_uses_openai_compatible_chat_format(monkeypatch):
    captured={}
    def post(url,**kwargs):
        captured.update(url=url,**kwargs)
        return FakeResponse(payload={"choices":[{"message":{"content":"  Analysis ready  "}}]})
    monkeypatch.setattr(gateway.requests,"post",post)
    answer=gateway.generate_chat_response("groq","secret","llama-test",[
        {"role":"system","content":"System"},{"role":"user","content":"Analyze BBCA"}
    ])
    assert answer=="Analysis ready"
    assert captured["url"]==gateway.PROVIDERS["groq"]["endpoint"]
    assert captured["headers"]["Authorization"]=="Bearer secret"
    assert captured["json"]["messages"][1]["content"]=="Analyze BBCA"

def test_gemini_translates_roles_and_system_instruction(monkeypatch):
    captured={}
    def post(url,**kwargs):
        captured.update(url=url,**kwargs)
        return FakeResponse(payload={"candidates":[{"content":{"parts":[{"text":"Gemini answer"},{"text":"second line"}]}}]})
    monkeypatch.setattr(gateway.requests,"post",post)
    answer=gateway.generate_chat_response("gemini","g-secret","gemini-test",[
        {"role":"system","content":"Be careful"},
        {"role":"user","content":"Question"},
        {"role":"assistant","content":"Prior answer"},
        {"role":"user","content":"Follow up"},
    ])
    assert answer=="Gemini answer\nsecond line"
    assert captured["params"]=={"key":"g-secret"}
    assert captured["json"]["systemInstruction"]["parts"][0]["text"]=="Be careful"
    assert [x["role"] for x in captured["json"]["contents"]]==["user","model","user"]

def test_missing_key_invalid_provider_and_bad_messages_rejected():
    with pytest.raises(ValueError,match="API key"):
        gateway.generate_chat_response("groq","","model",[{"role":"user","content":"Hi"}])
    with pytest.raises(ValueError,match="Provider"):
        gateway.generate_chat_response("other","key","model",[{"role":"user","content":"Hi"}])
    with pytest.raises(ValueError,match="At least one user"):
        gateway.generate_chat_response("groq","key","model",[{"role":"system","content":"Only system"}])

def test_provider_http_error_is_reported(monkeypatch):
    monkeypatch.setattr(gateway.requests,"post",lambda *a,**k:FakeResponse(429,text="rate limited"))
    with pytest.raises(RuntimeError,match="429"):
        gateway.generate_chat_response("groq","key","model",[{"role":"user","content":"Hi"}])

def test_empty_provider_response_rejected(monkeypatch):
    monkeypatch.setattr(gateway.requests,"post",lambda *a,**k:FakeResponse(payload={"candidates":[]}))
    with pytest.raises(RuntimeError,match="no response candidate"):
        gateway.generate_chat_response("gemini","key","model",[{"role":"user","content":"Hi"}])

def test_message_size_and_generation_bounds():
    with pytest.raises(ValueError,match="12,000"):
        gateway.generate_chat_response("groq","key","model",[{"role":"user","content":"x"*12001}])
    with pytest.raises(ValueError,match="Temperature"):
        gateway.generate_chat_response("groq","key","model",[{"role":"user","content":"Hi"}],temperature=3)
