import { strToU8,zipSync } from 'fflate'
// @vitest-environment jsdom
import { describe,expect,it } from 'vitest'

import { compareWordDraftWitness, parseWordDraftWitness } from './preview-word-draft-witness'
const W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
const A='http://schemas.openxmlformats.org/drawingml/2006/main'
const R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'

const xml='<w:document xmlns:w="'+W+'" xmlns:a="'+A+'" xmlns:r="'+R+'"><w:body>'+
 '<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:t>实际文章</w:t></w:r></w:p>'+
 '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>关键标题</w:t></w:r></w:p>'+
 '<w:p><w:r><w:t>真实正文</w:t></w:r></w:p>'+
 '<w:tbl><w:tr><w:tc><w:p><w:r><w:t>证据</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>结论</w:t></w:r></w:p></w:tc></w:tr></w:tbl>'+
 '<w:p><w:r><w:drawing><a:blip r:embed="rIdImage"/></w:drawing></w:r></w:p>'+
 '<w:p><w:r><w:t>最后一段。</w:t></w:r></w:p></w:body></w:document>'

const png=Uint8Array.from([137,80,78,71,13,10,26,10,1,2,3])
const rel='<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdImage" Type="'+R+'/image" Target="media/image1.png"/></Relationships>'

const fixture=(body=xml,rels=rel,image=png)=>zipSync({'word/document.xml':strToU8(body),
 'word/_rels/document.xml.rels':strToU8(rels),'word/media/image1.png':image})

describe('draft-only exact independent structural witness',()=>{
 it('binds actual Word title, full ordered text, heading, table and ordered original media',async()=>{
   const witness=await parseWordDraftWitness(fixture())
   expect(witness.title).toBe('实际文章')
   expect(witness.body).toBe('实际文章 关键标题 真实正文 证据 结论 最后一段。')
   expect(witness.headings).toEqual([{level:1,text:'关键标题'}])
   expect(witness.tables).toEqual([[['证据','结论']]])
   expect(witness.images).toHaveLength(1)
   expect(witness.images[0]).toMatch(/^sha256:[a-f0-9]{64}$/)
   expect(compareWordDraftWitness(witness,{...witness})).toEqual([])
   expect(compareWordDraftWitness(witness,{...witness,title:'文件名'})).toEqual(['TITLE'])
   expect(compareWordDraftWitness(witness,{...witness,body:witness.body.replace('最后一段。','')})).toContain('BODY')
   expect(compareWordDraftWitness(witness,{...witness,headings:[]})).toContain('HEADINGS')
   expect(compareWordDraftWitness(witness,{...witness,tables:[[[]]]})).toContain('TABLES')
   expect(compareWordDraftWitness(witness,{...witness,images:['sha256:'+'0'.repeat(64)]})).toContain('IMAGES')
 })
 it('refuses external, traversal or missing media and non-native title/structure',async()=>{
   for(const bad of [rel.replace('media/image1.png','https://example.com/image1.png'),rel.replace('media/image1.png','../image1.png'),rel.replace('rIdImage','wrong')]){
     await expect(parseWordDraftWitness(fixture(xml,bad))).rejects.toThrow()
   }

   await expect(parseWordDraftWitness(fixture(xml.replace('Title','Normal')))).rejects.toThrow()
   await expect(parseWordDraftWitness(fixture(xml.replace('<w:tc>','<w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>')))).rejects.toThrow()
 })
})

import { wordDraftUploadName } from './preview-word-draft-witness'
it('derives an exact safe upload display name from the Word title without changing source bytes',()=>{
  expect(wordDraftUploadName('AI 如何认识一个品牌？从答案到证据链')).toBe('AI 如何认识一个品牌？从答案到证据链.docx')

  for(const invalid of ['../other','hidden/file','title?','title.','  title','bad'+String.fromCharCode(10)+'name']){
    expect(()=>wordDraftUploadName(invalid)).toThrow('WORD_TITLE_FILENAME_UNQUALIFIED')
  }
})
