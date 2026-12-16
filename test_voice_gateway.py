import asyncio
import json
import unittest
from unittest.mock import patch
import voice_app as v

class FakeSocket:
    def __init__(self): self.events=[]
    async def send_json(self,event): self.events.append(event)
    async def send_bytes(self,data): self.events.append(data)
class FakeUpstream:
    def __init__(self,ws): self.ws=ws; self.i=0
    async def send(self,data): self.sent=json.loads(data)
    async def recv(self):
        self.i+=1
        if self.i==1: return json.dumps({"type":"delta","content":"Hello there. "})
        if self.i==2:
            for _ in range(200):
                if any(isinstance(x,bytes) for x in self.ws.events): break
                await asyncio.sleep(.005)
            else: raise AssertionError("Audio did not overlap LLM")
            return json.dumps({"type":"delta","content":"Next phrase!"})
        return json.dumps({"type":"done"})
class VoiceTest(unittest.IsolatedAsyncioTestCase):
    def test_buffer(self):
        b=v.PhraseBuffer()
        self.assertEqual(b.feed("Hello there. Next"),["Hello there."])
        self.assertEqual(b.feed(" sentence!",True),["Next sentence!"])
    def test_languages(self):
        with self.assertRaises(ValueError): v.Settings(stt_language="en").check()
        with self.assertRaises(ValueError): v.Settings(tts_language="mr").check()
        self.assertEqual(v.Settings(tts_language="en").check().tts_language,"en")
    async def test_overlapping_phrase_pipeline(self):
        ws=FakeSocket(); upstream=FakeUpstream(ws); history=[]
        with patch.object(v,"transcribe",return_value="question"), patch.object(v,"synthesize",return_value=(b"\x00\x00"*100,24000)):
            await v.voice_turn(ws, upstream, v.Settings(), history,b"\x00\x00")
        self.assertEqual(ws.events[-1]["type"],"done")
        self.assertEqual(history[-1]["content"],"Hello there. Next phrase!")
        self.assertEqual(sum(isinstance(x,bytes) for x in ws.events),2)
        self.assertEqual(upstream.sent["messages"][-1]["content"],"question")
if __name__=="__main__": unittest.main()
