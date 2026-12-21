#!/usr/bin/env python3
"""No-GPU regressions for reasoning serialization, real tokenizer with a tiny vocabulary.

Run from a checkout: python3 -B bench/ud_loopfast/test_reasoning_tool_literals.py
The actual 6657-ID hardware fixture is verified by the separate receipt analyzer.
"""
from pathlib import Path
import argparse,copy,importlib.util,json,os,sys,tempfile,unittest
from unittest import mock

def service(enabled=False,context=393216):
    out=S.Service(S.MockEngine(TOK,'',max_context=context),TOK,TEMPLATE)
    out.apply_settings(S.model_settings({'reasoning_tool_literals_plain':enabled}))
    return out

def parsed(req):return F.openai_to_messages(copy.deepcopy(req))
def encoded(s,req,**kw):return s.encode_prompt(*parsed(req),**kw)

class ReasoningLiterals(unittest.TestCase):
    def test_only_reasoning_quote_loses_special_identity(self):
        off,on=encoded(service(),REQ),encoded(service(True),REQ)
        no_quote=copy.deepcopy(REQ)
        no_quote['messages'][1]['reasoning_content']='Quoted example is text é你.'
        structural=encoded(service(),no_quote)
        special=TOK.encode('<tool_call>',parse_special=True)[0]
        self.assertGreater(structural.count(special),0)
        self.assertEqual(off.count(special),structural.count(special)+1)
        self.assertEqual(on.count(special),structural.count(special))
        close=TOK.encode('</tool_call>',parse_special=True)[0]
        self.assertGreater(structural.count(close),0)
        self.assertEqual((off.count(close),on.count(close)),(structural.count(close),)*2)
        self.assertEqual(TOK.decode(off),TOK.decode(on))
        self.assertEqual(len(on)-len(off),len('<tool_call>')-1)

    def test_all_tool_literals_are_text_only_in_string_reasoning(self):
        for tag in F.TOOL_LITERAL_TAGS:
            item={'role':'assistant','reasoning_content':'Quoted '+tag+' é你',
                  'content':tag,'name':tag,'tool_calls':[{'function':{'name':'f','arguments':{'x':tag}}}]}
            original=copy.deepcopy(item)
            off=F.mark_think_literals([item],None,TAGS)[0][0]
            on=F.mark_think_literals([item],None,TAGS,reasoning_tool_literals_plain=True)[0][0]
            self.assertEqual(item,original)
            self.assertEqual({k:v for k,v in on.items()if k!='reasoning_content'},
                             {k:v for k,v in off.items()if k!='reasoning_content'})
            text,plain=F.unmark_think_literals(on['reasoning_content'],TAGS)
            ids=TOK.encode(text,parse_special=True,plain=plain)
            self.assertEqual(TOK.decode(ids),original['reasoning_content'])
            self.assertNotIn(TOK.encode(tag,parse_special=True)[0],ids)

    def test_other_roles_inline_content_and_nonstring_reasoning_unchanged(self):
        text=' '.join(F.TOOL_LITERAL_TAGS)+' <think> </think> <|im_start|> <|im_end|>'
        msgs=[{'role':role,'content':text,'reasoning_content':text}for role in('system','user','tool')]
        msgs += [{'role':'assistant','content':text,'reasoning_content':{'text':text}},
                 {'role':'assistant','content':'<think>'+text+'</think>answer','reasoning_content':None}]
        tools=[{'name':'echo','description':text,'parameters':{'type':'object','description':text}}]
        self.assertEqual(F.mark_think_literals(msgs,tools,TAGS),
                         F.mark_think_literals(msgs,tools,TAGS,reasoning_tool_literals_plain=True))

    def test_default_and_strict_model_config(self):
        self.assertFalse(service().reasoning_tool_literals_plain)
        with mock.patch.dict(os.environ,{'STRATA_REASONING_TOOL_LITERALS_PLAIN':'1'}):
            self.assertFalse(S.model_settings({'env':{'reasoning_tool_literals_plain':'1'}})['reasoning_tool_literals_plain'])
        for bad in(None,0,1,'true','false',[],{}):
            with self.subTest(value=bad),self.assertRaisesRegex(ValueError,'reasoning_tool_literals_plain'):
                S.model_settings({'reasoning_tool_literals_plain':bad})

    def test_incremental_encoder_survives_policy_switch(self):
        current=service();before=encoded(current,REQ)
        current.apply_settings(S.model_settings({'reasoning_tool_literals_plain':True}))
        enabled=encoded(current,REQ);full=service(True);full.prompts=None
        self.assertEqual(enabled,encoded(full,REQ));self.assertNotEqual(enabled,before)
        current.apply_settings(S.model_settings({}))
        self.assertEqual(encoded(current,REQ),before)
        self.assertEqual(encoded(current,REQ,store=False),before)

    def test_same_history_has_same_ids_across_sampling(self):
        current=service(True);expected=encoded(current,REQ)
        for temperature,top_p,seed in[(0,1,1234),(.9,.7,2),(1.4,.95,None)]:
            req=copy.deepcopy(REQ);req.update(temperature=temperature,top_p=top_p,seed=seed)
            self.assertEqual(encoded(current,req),expected)

    def test_unloaded_model_counter_uses_target_policy(self):
        with tempfile.TemporaryDirectory()as td:
            config=Path(td)/'target.json';config.write_text('{}')
            current=service();target={'id':'other','current':False,'config':str(config)}
            cfg={'model_name':'other','reasoning_tool_literals_plain':True}
            with mock.patch.object(current,'requested_model',return_value=target),\
                 mock.patch.object(current,'model_config',return_value=(cfg,S.model_settings(cfg),TOK,TEMPLATE)),\
                 mock.patch.object(S,'engine_exe',return_value='/not-started'),\
                 mock.patch.object(S,'effort_end_args',return_value=[]):
                counter=current.counter_for('other')
                self.assertEqual(encoded(counter,REQ,store=False),encoded(service(True),REQ))
                self.assertFalse(hasattr(counter.engine,'generate'))

    def test_limit_counts_plain_ids_without_shrinking_answer_budget(self):
        cap=512;old=service().prepare(*parsed(REQ),cap,req=REQ)
        new=service(True).prepare(*parsed(REQ),cap,req=REQ)
        self.assertEqual((old[2],new[2]),(cap,cap));self.assertGreater(len(new[0]),len(old[0]))
        context=len(old[0])+cap+S.CTX_SLACK
        self.assertEqual(service(False,context).prepare(*parsed(REQ),cap)[2],cap)
        with self.assertRaisesRegex(ValueError,'exceeds the context window'):
            service(True,context).prepare(*parsed(REQ),cap)

def main():
    global S,F,TOK,TEMPLATE,TAGS,REQ
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2])
    ap.add_argument('--candidate-dir',type=Path)
    args=ap.parse_args();root=args.source.resolve()
    sys.path[:0]=[str(root),str(root/'tools')]
    if args.candidate_dir:
        spec=importlib.util.spec_from_file_location('serve',root/'serve/__init__.py',
            submodule_search_locations=[str(args.candidate_dir/'serve'),str(root/'serve')])
        pkg=importlib.util.module_from_spec(spec);sys.modules['serve']=pkg;spec.loader.exec_module(pkg)
    from serve import server,frontend
    import strata_tokenizer as ST
    S,F=server,frontend
    tags=['<think>','</think>','<tool_call>','</tool_call>','<tool_response>','</tool_response>',
          '<|im_start|>','<|im_end|>','<|endoftext|>']
    b2u=ST.bytes_to_unicode();TOK=ST.Tokenizer([b2u[b]for b in range(256)]+tags,[],[1]*256+[4]*len(tags))
    TEMPLATE=F.ChatTemplate(root/'serve/chat_template.jinja');TAGS=F.literal_tags(TOK.control_tokens)
    REQ={'messages':[{'role':'user','content':'work'},
                    {'role':'assistant','reasoning_content':'Quoted <tool_call> is text é你.','content':None,
                     'tool_calls':[{'id':'fixed','type':'function','function':{'name':'echo','arguments':'{"x":"ok"}'}}]},
                    {'role':'tool','tool_call_id':'fixed','content':'ok'},
                    {'role':'user','content':'next'}],
         'tools':[{'type':'function','function':{'name':'echo','parameters':{'type':'object'}}}]}
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ReasoningLiterals))
    if not result.wasSuccessful():raise SystemExit(1)

if __name__=='__main__':main()
