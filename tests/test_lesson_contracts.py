import copy
import unittest
from planrag.schemas.lesson import LessonPlanRequest, LessonPlan, LessonSourceMap
from planrag.services.lesson_contracts import validate_lesson_request, validate_lesson_plan, apply_request_defaults, resolve_template


def sample():
    cited = dict(content='理解除法估算方法。', source_ids=[])
    return dict(title='除法估算教案', basic_info=dict(topic='除法估算', subject='数学', grade='三年级',
        textbook=None, lesson_count=1, duration_minutes=40), learner_analysis=cited,
        teaching_objectives=[dict(id='O1', **cited)], key_points=[cited], difficult_points=[cited],
        preparation=dict(teacher=['例题'], student=[]), periods=[dict(period_index=1, title='第一课时', activities=[
            dict(id='A1', name='例题讲解与练习', duration_minutes=40, teaching_role='概念讲解', teaching_methods=['讲解'],
                 objective_ids=['O1'], teacher_activity='展示例题并引导估算。', student_activity='计算并说明理由。',
                 design_intent='掌握估算方法。', assessment='解释近似数选择。', exercise_ids=['E1'], source_ids=[])])],
        exercises=[dict(id='E1', purpose='课堂练习', question='估算238÷4。', answer='约60。',
                        explanation='将238看作240。', objective_ids=['O1'], source_ids=[])],
        homework=dict(instructions=['复习估算方法。'], exercise_ids=[]), board_plan='取近似数→口算→检查合理性',
        reflection_prompts=['学生能否说明估算依据？'], assumptions=['先备知识需教师确认。'])


class LessonContractsTests(unittest.TestCase):
    def test_valid_roundtrip(self):
        plan = validate_lesson_plan(sample())
        self.assertEqual(LessonPlan.model_validate_json(plan.model_dump_json()), plan)

    def test_request_missing_and_defaults_explicit(self):
        request = LessonPlanRequest(user_input='写教案', topic='除法估算', subject='数学', grade='三年级')
        original = request.model_dump()
        with self.assertRaises(ValueError): validate_lesson_request(request, require_ready=True)
        unchanged, records = apply_request_defaults(request)
        self.assertIsNone(unchanged.lesson_count); self.assertEqual(records, [])
        ready, records = apply_request_defaults(request, accept_defaults=True)
        validate_lesson_request(ready, require_ready=True)
        self.assertEqual([r.value for r in records], [1, 40])
        self.assertEqual(request.model_dump(), original)
        self.assertIsNone(ready.textbook)

    def test_invalid_types_and_blank_text(self):
        for value in (True, 0, -1, 1.5, '1'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                LessonPlanRequest(user_input='需求', lesson_count=value)
        with self.assertRaises(ValueError): LessonPlanRequest(user_input='  ')
        with self.assertRaises(ValueError): LessonPlanRequest(user_input='需求', secret='key')

    def test_timing_and_period_count(self):
        for update in ('duration', 'count', 'order'):
            data = sample()
            if update == 'duration': data['periods'][0]['activities'][0]['duration_minutes'] = 39
            if update == 'count': data['basic_info']['lesson_count'] = 2
            if update == 'order': data['periods'][0]['period_index'] = 2
            with self.assertRaises(ValueError): validate_lesson_plan(data)

    def test_duplicate_ids(self):
        for field in ('teaching_objectives', 'exercises'):
            data = sample(); data[field].append(copy.deepcopy(data[field][0]))
            with self.assertRaises(ValueError): validate_lesson_plan(data)

    def test_unknown_references_and_coverage(self):
        for kind in ('objective', 'exercise', 'coverage'):
            data = sample(); a = data['periods'][0]['activities'][0]
            if kind == 'objective': a['objective_ids'] = ['missing']
            elif kind == 'exercise': data['homework']['exercise_ids'] = ['missing']
            else:
                a['objective_ids'] = []; data['exercises'][0]['objective_ids'] = []
            with self.assertRaises(ValueError): validate_lesson_plan(data)

    def test_source_map_multiple_origins_and_unknown_source(self):
        data = sample(); data['key_points'][0] = dict(content='重点', source_ids=['R1'])
        origin = dict(resource_id='r', unit_id='u', chunk_id='c', location_status='id_only')
        mapping = LessonSourceMap(sources={'R1': [origin, dict(origin, resource_id='r2')]})
        validate_lesson_plan(data, sources=mapping)
        with self.assertRaises(ValueError): validate_lesson_plan(data)
        with self.assertRaises(ValueError): validate_lesson_plan(data, sources={'sources': {}})
        with self.assertRaises(ValueError): LessonSourceMap(sources={'R1': []})

    def test_request_alignment_and_no_invented_textbook(self):
        request = LessonPlanRequest(user_input='需求', **sample()['basic_info'])
        validate_lesson_plan(sample(), request=request)
        data = sample(); data['basic_info']['textbook'] = '虚构教材'
        with self.assertRaises(ValueError): validate_lesson_plan(data, request=request)

    def test_template_isolated_and_unknown(self):
        template = resolve_template(); template['sections'].clear()
        self.assertTrue(resolve_template()['sections'])
        with self.assertRaises(ValueError): resolve_template('missing')

    def test_multi_period_and_required_sections(self):
        data = sample(); data['basic_info']['lesson_count'] = 2
        second = copy.deepcopy(data['periods'][0]); second['period_index'] = 2
        second['activities'][0]['id'] = 'A2'; data['periods'].append(second)
        validate_lesson_plan(data)
        del data['board_plan']
        with self.assertRaises(ValueError): validate_lesson_plan(data)


if __name__ == '__main__': unittest.main()
