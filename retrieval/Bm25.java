// Plain BM25: Lucene StandardAnalyzer defaults, k1=1.2, b=0.75, chunk text only, question as written
// Usage: java -cp anserini-2.4.0-fatjar.jar retrieval/Bm25.java <chunks jsonl> <queries tsv> <output run file>
import com.fasterxml.jackson.databind.*;
import java.io.*;
import java.nio.file.*;
import java.text.Normalizer;
import org.apache.lucene.analysis.standard.StandardAnalyzer;
import org.apache.lucene.document.*;
import org.apache.lucene.index.*;
import org.apache.lucene.search.*;
import org.apache.lucene.search.similarities.BM25Similarity;
import org.apache.lucene.store.*;
import org.apache.lucene.util.*;

public class Bm25 {
  static String nfc(String s) { return Normalizer.normalize(s, Normalizer.Form.NFC); }

  public static void main(String[] x) throws Exception {
    StandardAnalyzer an = new StandardAnalyzer();
    ObjectMapper json = new ObjectMapper();
    Directory dir = new ByteBuffersDirectory();
    try (IndexWriter w = new IndexWriter(dir, new IndexWriterConfig(an).setRAMBufferSizeMB(512));
         BufferedReader r = Files.newBufferedReader(Path.of(x[0]))) {
      String l;
      while ((l = r.readLine()) != null) {
        JsonNode o = json.readTree(l);
        Document d = new Document();
        d.add(new StringField("id", o.get("chunk_id").asText(), Field.Store.YES));
        d.add(new TextField("text", nfc(o.get("text").asText()), Field.Store.NO));
        w.addDocument(d);
      }
      w.forceMerge(1);
    }
    try (DirectoryReader r = DirectoryReader.open(dir);
         PrintWriter out = new PrintWriter(x[2], "UTF-8");
         BufferedReader q = Files.newBufferedReader(Path.of(x[1]))) {
      IndexSearcher s = new IndexSearcher(r);
      IndexSearcher.setMaxClauseCount(1 << 16);
      s.setSimilarity(new BM25Similarity(1.2f, 0.75f));
      QueryBuilder qb = new QueryBuilder(an); // a repeated query term is added once per occurrence
      System.out.println("Lucene " + Version.LATEST + ", chunks " + r.numDocs());
      String l;
      while ((l = q.readLine()) != null) {
        String[] c = l.split("\t", 2);
        TopDocs t = s.search(qb.createBooleanQuery("text", nfc(c[1]), BooleanClause.Occur.SHOULD), 1000);
        int rank = 1;
        for (ScoreDoc h : t.scoreDocs)
          out.println(c[0] + " Q0 " + s.storedFields().document(h.doc).get("id") + " " + rank++ + " " + h.score + " bm25");
      }
    }
  }
}
