"""Validated LessonPlan -> editable DOCX, without model calls."""
from pathlib import Path
from uuid import uuid4
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from planrag.schemas.lesson import LessonSourceMap
from planrag.services.lesson_contracts import validate_lesson_plan


def export_lesson_docx(lesson, sources, output, *, request=None):
    plan = validate_lesson_plan(lesson, request=request, sources=sources)
    mapping = LessonSourceMap.model_validate(sources.model_dump() if isinstance(sources, LessonSourceMap) else sources)
    output = Path(output)
    if output.exists(): raise ValueError('output_exists')
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin = section.bottom_margin = Cm(2)
    section.left_margin = section.right_margin = Cm(2.2)
    for name, size in [('Normal', 11), ('Title', 18), ('Heading 1', 15), ('Heading 2', 12)]:
        style = doc.styles[name]
        style.font.name = 'Times New Roman'; style.font.size = Pt(size)
        style.font.color.rgb = RGBColor(0, 0, 0)
        fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
        fonts.set(qn('w:eastAsia'), '宋体')
        for attr in list(fonts.attrib):
            if 'Theme' in attr: del fonts.attrib[attr]
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.line_spacing = 1.1
    for border in doc.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):
        border.set(qn('w:val'), 'nil')
    footer = section.footer.paragraphs[0]; footer.alignment = 1
    field = OxmlElement('w:fldSimple'); field.set(qn('w:instr'), 'PAGE'); footer._p.append(field)
    doc.add_heading(plan.title, 0)
    used = set()
    def refs(ids):
        used.update(ids)
        return '〔' + '、'.join(ids) + '〕' if ids else ''
    def para(text): doc.add_paragraph(text)
    def heading(text): doc.add_heading(text, 1)
    def cited(item): para(item.content + refs(item.source_ids))
    b = plan.basic_info
    para(f'学科：{b.subject}；年级：{b.grade}；主题：{b.topic}')
    para(f'教材：{b.textbook or "未指定"}；课时：{b.lesson_count}；每课时：{b.duration_minutes} 分钟')
    heading('学情分析'); cited(plan.learner_analysis)
    heading('教学目标')
    for item in plan.teaching_objectives: para(f'{item.id}　{item.content}' + refs(item.source_ids))
    heading('教学重点')
    for item in plan.key_points: cited(item)
    heading('教学难点')
    for item in plan.difficult_points: cited(item)
    heading('教学准备')
    para('教师：' + '；'.join(plan.preparation.teacher))
    para('学生：' + ('；'.join(plan.preparation.student) or '无特别要求'))
    heading('教学过程')
    exercises = {x.id: x for x in plan.exercises}
    for period in plan.periods:
        doc.add_heading(f'第 {period.period_index} 课时：{period.title}', 2)
        for a in period.activities:
            doc.add_heading(f'{a.name}（{a.duration_minutes} 分钟）', 2)
            table = doc.add_table(rows=0, cols=2); table.style = 'Table Grid'
            table.autofit = False; table.columns[0].width = Cm(2.8); table.columns[1].width = Cm(13.8)
            for label, text in [('项目', '活动内容'), ('目标与方法', '、'.join(a.objective_ids)+'；'+a.teaching_role+'；'+'、'.join(a.teaching_methods)),
                ('教师活动', a.teacher_activity), ('学生活动', a.student_activity),
                ('设计意图', a.design_intent), ('评价方式', a.assessment),
                ('对应练习', '\n'.join(f'{eid}：{exercises[eid].question}' for eid in a.exercise_ids) or '无'),
                ('参考材料', refs(a.source_ids) or '原创教学设计')]:
                cells = table.add_row().cells
                cells[0].text, cells[1].text = label, text
                cells[0].width, cells[1].width = Cm(2.8), Cm(13.8)
            repeat = OxmlElement('w:tblHeader'); table.rows[0]._tr.get_or_add_trPr().append(repeat)
            for cell in table.rows[0].cells:
                shade = OxmlElement('w:shd'); shade.set(qn('w:fill'), 'EEEEEE'); cell._tc.get_or_add_tcPr().append(shade)
    heading('练习与参考答案')
    for e in plan.exercises:
        doc.add_heading(f'{e.id}　{e.purpose}', 2)
        for text in ['题目：'+e.question+refs(e.source_ids), '参考答案：'+e.answer, '解析：'+e.explanation]:
            p = doc.add_paragraph(text); p.paragraph_format.keep_with_next = True
        para('关联目标：'+'、'.join(e.objective_ids))
    heading('课后作业')
    for instruction in plan.homework.instructions: para(instruction)
    for eid in plan.homework.exercise_ids: para(f'{eid}：{exercises[eid].question}（答案见练习部分）')
    heading('板书设计'); para(plan.board_plan)
    heading('课后反思提示')
    for text in plan.reflection_prompts: para(text)
    if plan.assumptions:
        heading('设计说明与假设')
        for text in plan.assumptions: para(text)
    if used:
        heading('参考材料')
        for sid in sorted(used, key=lambda s: int(s[1:])):
            for source in mapping.sources[sid]:
                p = source.provenance
                if p is None:
                    para(f'{sid}：参考材料（原始位置未解析，完整标识见配套来源文件）。')
                else:
                    loc = p.location.model_dump(exclude_none=True)
                    page = loc.get('slide_number', loc.get('page_number'))
                    label = f'，第 {page} 页' if page is not None else ''
                    para(f'{sid}：{Path(p.source_path).name}{label}'+(f'，{p.title}' if p.title else ''))
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(f'.{uuid4().hex}.docx')
    try:
        doc.save(temp)
        # Windows rename refuses to overwrite an existing destination.
        temp.rename(output)
    finally:
        if temp.exists(): temp.unlink()
    return output
