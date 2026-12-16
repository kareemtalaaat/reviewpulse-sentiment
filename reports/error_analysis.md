# Error analysis

1560 of 13783 test reviews were misclassified. Confidence is the model's
probability for the label it chose, so the top rows are the confident mistakes.

## Tag counts

- contains a negator: 1192
- positive called negative: 971
- contrast inside the review: 852
- negative called positive: 589
- intensifier or exclamation: 539
- very short review: 90

## Confusion by language

- ar: true negative called positive: 580
- ar: true positive called negative: 776
- en: true negative called positive: 9
- en: true positive called negative: 195

## The ten most confident mistakes

- [ar] true negative, predicted positive at 0.997: خمس نجوم للقبح
- [en] true positive, predicted negative at 0.99: Not too screamy not to masculine but just right.
- [ar] true negative, predicted positive at 0.99: انا جديدة في عالم الروايات استمتعت بغرابتها
- [en] true positive, predicted negative at 0.988: We made the drive all the way from North Scottsdale... and I was not one bit disappointed!
- [ar] true positive, predicted negative at 0.984: لم يكن لدي معرفة بمن هو تركي الدخيل حتى قرأت كتاب بنات الرياض و قرأت تعليق الكاتبة عليه,وعندما قرأت الكتاب أعجبني ككتاب مسلي (خفيف ظريف و لطيف) ليس أكثر ولم يعجبني احساس التعالي الذي تلمحه في الصفحات.
- [en] true positive, predicted negative at 0.981: Garbo, who showed right off the bat that her talents could carry over from the silent era (I wanted to see some of her silent work, but Netflix doesn't seem to be stocking them.
- [ar] true negative, predicted positive at 0.974: ممتع قليلاً .
- [ar] true negative, predicted positive at 0.973: مانمت ليلتها و المراجع اللي رجع لها غازي غزيره وقويه . رائعه وتستحق القراءه
- [en] true positive, predicted negative at 0.971: Not much dialogue, not much music, the whole film was shot as elaborately and aesthetically like a sculpture.
- [ar] true positive, predicted negative at 0.968: التقييم لأسلوب الكاتب فقط، أما الكتاب فلم يزد لي شيئًا جديدًا! و أغلب المقالات موضوعها مكرر، ببساطه لم أستمتع كثيرًا أثناء القراءة ! أستطيع القول أنه فقط غير نظرتي لباولو كويلو، و زادني إصرارًا لقراءة روايات باولو.

## What the tags suggest

The largest single group is Arabic negative reviews called positive: the Arabic
side of the training data is 5.2 negatives to 1 positive, so the model leans
positive and the class_weight='balanced' setting only partly offsets it. Short
reviews are the second group: a four-word review carries little vocabulary, and
the TF-IDF model has nothing else to go on.
