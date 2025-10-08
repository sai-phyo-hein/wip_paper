"""
Custom Graph Extractor Module

This module provides the CustomGraphExtractor class for extracting structured graph data
from unstructured text using Large Language Models (LLMs). The extractor identifies entities
(nodes) and relationships (edges) in text and converts them into GraphDocument objects
suitable for knowledge graph construction.

Key Features:
- Entity extraction with type classification
- Relationship extraction between identified entities
- Text preprocessing for improved extraction accuracy
- Batch processing of multiple documents
- Verbose logging for debugging and monitoring

Classes:
    CustomGraphExtractor: Main class for graph extraction from text documents
"""

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_experimental.graph_transformers.llm import GraphDocument
from langchain_community.graphs.graph_document import Node, Relationship
from langchain_core.documents import Document
import re
from typing import List, Tuple, Dict
import time

class CustomGraphExtractor:
    def __init__(self, llm, verbose=False, node_temperature=0.6, relationship_temperature=0.2, top_k=120, top_p=0.99):
        """Initialize the CustomGraphExtractor.

        Args:
            llm: The base language model to use for extraction tasks.
            verbose (bool): Whether to enable verbose logging. Defaults to False.
            node_temperature (float): Temperature for node extraction. Defaults to 1.0.
            relationship_temperature (float): Temperature for relationship extraction. Defaults to 0.3.
            top_k (int): Top-k sampling parameter. Defaults to 64.
            top_p (float): Top-p (nucleus) sampling parameter. Defaults to 0.95.
        """
        self.base_llm = llm
        self.verbose = verbose
        self.node_temperature = node_temperature
        self.relationship_temperature = relationship_temperature
        self.top_k = top_k
        self.top_p = top_p
        
        self.node_prompt = PromptTemplate(
            input_variables=["text"],
            template="""You are a top-tier algorithm designed for building knowledge graphs from the text.

Your task is to analyze the following text and extract ALL entities.

INSTRUCTIONS:
1. Identify ALL proper phrases and specific named phrases from the text as entities - WIHTOUT MISSING ANY
2. Be precise and accurate as in the text
3. Consider them all as entities
4. Classify each entity by its most appropriate type
5. Use specific and consistent entity types

CRITICAL: Format your response EXACTLY as shown below. Each line must have BOTH entity name AND type:
ENTITY: entity_name | TYPE: entity_type

STRICT Constraints: 
- EVERY line must start with "ENTITY:"
- EVERY line must contain " | TYPE:"
- No explanations or extra text
- No notes or comments
- No line breaks within entities
- No deviation from this format whatsoever
- Never copy the example entities below

Example format :
```(DO NOT copy or DO NOT use these examples, YOU MUST EXTRACT from the given text)
ENTITY: Apple Inc | TYPE: ORGANIZATION
ENTITY: Cupertino | TYPE: LOCATION
```

IMPORTANT: Every single entity you extract must follow this exact format:
ENTITY: [name] | TYPE: [type]

Now extract the unique entities from this text: {text}

"""
        )
        
        self.relationship_prompt = PromptTemplate(
            input_variables=["text", "entities"],
            template="""You are a top-tier algorithm designed for extracting information from the text. 
Extract relationships between given list of entities from text.

LIST OF ENTITIES TO USE: {entities}

TEXT: {text}

INSTRUCTIONS:
1. Take your time to carefully read the text
2. ONLY use the entities from the LIST OF ENTITIES TO USE and TEXT provided.
3. NEVER create or invent any new entities that are not in the provided list.
4. Find verb phrases or actions or connections in the text that connect those entities and their pronouns
5. ONLY include verb phrases or actions or connections that exist in the text - NEVER create or invent any new ones
6. Considering those verb phrases or actions or connections as relationships between the entities
7. Carefully structure subject-verb-object relationships, where the subject and object are entities from the provided list and the verb is the relationship connecting them

FORMAT (follow exactly):
RELATIONSHIP: Entity | relationship | Entity

CRITICAL CONSTRAINTS:
- ONLY extract relationships that exist in the provided TEXT
- NEVER create fictional relationships
- NEVER copy any example relationships
- Each line must start with "RELATIONSHIP:"
- Use the exact entity names from the ENTITIES list
- Use relationships that actually appear in the text

Now analyze the text and find ONLY the relationships that actually exist:"""
        )
        
        # Note: We'll set temperature dynamically during extraction calls
        self.node_chain = self.node_prompt | self.base_llm | StrOutputParser()
        self.relationship_chain = self.relationship_prompt | self.base_llm | StrOutputParser()

    def _set_llm_temperature(self, temperature: float):
        """Set the temperature, top_k, and top_p of the base LLM.
        
        Args:
            temperature (float): The temperature to set for the LLM.
        """
        try:
            self.base_llm.temperature = temperature
            self._verbose_print(f"Set LLM temperature to {temperature}")
            
            # Set top_k if the LLM supports it
            if hasattr(self.base_llm, 'top_k'):
                self.base_llm.top_k = self.top_k
                self._verbose_print(f"Set LLM top_k to {self.top_k}")
            
            # Set top_p if the LLM supports it
            if hasattr(self.base_llm, 'top_p'):
                self.base_llm.top_p = self.top_p
                self._verbose_print(f"Set LLM top_p to {self.top_p}")
                
        except Exception as e:
            self._verbose_print(f"Warning: Could not set LLM parameters: {e}", "WARNING")

    def _verbose_print(self, message: str, level: str = "INFO"):
        """Print message only if verbose mode is enabled"""
        if self.verbose:
            timestamp = time.strftime("%H:%M:%S")
            print(f"[{timestamp}] {level}: {message}")

    def preprocess_text(self, text: str, sentences_per_chunk: int = 5) -> str:
        """Normalize text by removing problematic punctuation and standardizing company names.
        Also handles text splitting based on newlines or sentence boundaries.

        Args:
            text (str): The input text to preprocess.
            sentences_per_chunk (int): Number of sentences per chunk when splitting by sentences.

        Returns:
            str: The preprocessed text with standardized formatting.
        """
        if not text:
            return text
        
        self._verbose_print(f"Preprocessing text of length: {len(text)}")
        
        # Count newlines before removing them
        newline_count = text.count('\n')
        self._verbose_print(f"Found {newline_count} newlines in original text")
        
        # Store newline positions if we have 10 or more
        newline_positions = []
        if newline_count >= 10:
            current_pos = 0
            for i in range(newline_count):
                pos = text.find('\n', current_pos)
                if pos != -1:
                    newline_positions.append(pos)
                    current_pos = pos + 1
            self._verbose_print(f"Stored {len(newline_positions)} newline positions for splitting")
        
        # Apply standard replacements
        replacements = {
            ' Inc.': ' Inc',
            ' Corp.': ' Corp', 
            ' LLC.': ' LLC',
            ' Ltd.': ' Ltd',
            ' Co.': ' Co',
            ' L.P.': ' LP',
            ' S.A.': ' SA',
            ' U.S.': ' US',
            ' U.K.': ' UK',
            ' U.S.A.': ' USA',
            ' N.Y.': ' NY',
            ' L.A.': ' LA',
            '..': '.',
            ' .': '.',
        }

        processed_text = text
        replacement_count = 0
        for old, new in replacements.items():
            if old in processed_text:
                processed_text = processed_text.replace(old, new)
                replacement_count += 1
                self._verbose_print(f"Replaced '{old}' with '{new}'")
        
        # Remove all newlines and normalize whitespace
        processed_text = processed_text.replace('\n', ' ')
        original_length = len(processed_text)
        processed_text = ' '.join(processed_text.split())
        
        # Split text based on original newline count
        if newline_count >= 10:
            # Split by reconstructing chunks based on original newline positions
            self._verbose_print(f"Splitting text based on {len(newline_positions)} newline positions")
            # For simplicity, split into roughly equal chunks
            text_length = len(processed_text)
            chunk_size = text_length // min(10, newline_count)
            chunks = []
            for i in range(0, text_length, chunk_size):
                chunk = processed_text[i:i + chunk_size].strip()
                if chunk:
                    chunks.append(chunk)
            if chunks:
                processed_text = ' [CHUNK_BREAK] '.join(chunks)
                self._verbose_print(f"Split text into {len(chunks)} chunks based on newlines")
        else:
            # Split by sentences
            self._verbose_print(f"Splitting text by {sentences_per_chunk} sentences per chunk")
            # Simple sentence splitting (can be improved with NLTK if needed)
            sentences = re.split(r'[.!?]+\s+', processed_text)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            if len(sentences) > sentences_per_chunk:
                chunks = []
                for i in range(0, len(sentences), sentences_per_chunk):
                    chunk_sentences = sentences[i:i + sentences_per_chunk]
                    chunk = '. '.join(chunk_sentences)
                    if not chunk.endswith('.'):
                        chunk += '.'
                    chunks.append(chunk)
                
                processed_text = ' [CHUNK_BREAK] '.join(chunks)
                self._verbose_print(f"Split text into {len(chunks)} chunks by sentences")
        
        self._verbose_print(f"Applied {replacement_count} replacements")
        self._verbose_print(f"Text length after preprocessing: {len(processed_text)} (change: {len(processed_text) - original_length})")
        
        return processed_text

    def extract_nodes(self, text: str) -> List[Dict]:
        """Extract nodes/entities from text using dedicated node extraction.

        Args:
            text (str): The input text to extract entities from.

        Returns:
            List[Dict]: A list of dictionaries, each containing 'name' and 'type' keys for entities.
        """
        self._verbose_print("Starting node extraction")
        
        try:
            # Set temperature for node extraction
            self._set_llm_temperature(self.node_temperature)
            
            result = self.node_chain.invoke({"text": text})
            
            self._verbose_print(f"Node extraction LLM output: '{result[:500]}...'")
            
            nodes = self._parse_node_result(result)

            self._verbose_print(f"Extracted {len(nodes)} nodes")
            return nodes
            
        except Exception as e:
            error_msg = f"Error in node extraction: {e}"
            self._verbose_print(error_msg, "ERROR")
            print(error_msg)
            return []

    def _parse_node_result(self, result: str) -> List[Dict]:
        """Parse the LLM output for nodes using the ENTITY: name | TYPE: type format.

        Args:
            result (str): The raw LLM output containing entity information.

        Returns:
            List[Dict]: A list of dictionaries, each containing 'name' and 'type' keys for entities.
        """
        nodes = []
        
        try:
            self._verbose_print(f"Raw node extraction result: '{result[:200]}...'")
            
            lines = result.strip().split('\n')
            self._verbose_print(f"Found {len(lines)} lines to process")
            
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    self._verbose_print(f"Line {i+1}: Empty, skipping")
                    continue
                
                # Handle lines that start with ENTITY:
                if line.upper().startswith('ENTITY:'):
                    self._verbose_print(f"Line {i+1}: Processing ENTITY line: '{line}'")
                    
                    entity_part = line[7:].strip()  # Remove "ENTITY:" (7 characters)
                    
                    if '|' in entity_part and 'TYPE:' in entity_part.upper():
                        # Proper format: ENTITY: name | TYPE: type
                        parts = entity_part.split('|', 1)
                        name = parts[0].strip()
                        
                        type_part = parts[1].strip()
                        if type_part.upper().startswith('TYPE:'):
                            entity_type = type_part[5:].strip()  # Remove "TYPE:" (5 characters)
                        else:
                            entity_type = type_part
                    else:
                        # Malformed format: just entity name, no type
                        name = entity_part
                        entity_type = 'ENTITY'
                        self._verbose_print(f"Line {i+1}: Malformed format, using default type 'ENTITY'")
                    
                    if name:
                        # Clean up the name and type
                        formatted_name = name.strip().title()
                        formatted_type = entity_type.strip().upper()
                        
                        nodes.append({'name': formatted_name, 'type': formatted_type})
                        self._verbose_print(f"Entity {len(nodes)}: name='{formatted_name}', type='{formatted_type}'")
                    else:
                        self._verbose_print(f"Line {i+1}: No valid name found, skipping")
                
                # Handle standalone TYPE: lines (malformed output)
                elif line.upper().startswith('TYPE:') and nodes:
                    # This handles cases where TYPE is on a separate line
                    type_value = line[5:].strip()  # Remove "TYPE:" (5 characters)
                    if type_value and nodes[-1]['type'] == 'ENTITY':
                        nodes[-1]['type'] = type_value.upper()
                        self._verbose_print(f"Line {i+1}: Updated last entity type to '{type_value.upper()}'")
                    else:
                        self._verbose_print(f"Line {i+1}: Orphaned TYPE line, skipping: '{line}'")
                
                else:
                    self._verbose_print(f"Line {i+1}: Does not start with 'ENTITY:' or 'TYPE:', skipping: '{line[:50]}'")
                        
        except Exception as e:
            error_msg = f"Error parsing node result: {e}"
            self._verbose_print(error_msg, "ERROR")
            print(error_msg)
        
        return nodes

    def extract_relationships(self, text: str, nodes: List[Dict]) -> List[Dict]:
        """Extract relationships from text using dedicated relationship extraction.

        Args:
            text (str): The input text to extract relationships from.
            nodes (List[Dict]): List of entities to find relationships between.

        Returns:
            List[Dict]: A list of dictionaries, each containing 'source', 'relation', and 'target' keys.
        """
        self._verbose_print("Starting relationship extraction")
        
        if not nodes:
            self._verbose_print("No nodes provided for relationship extraction")
            return []
        
        try:
            # Set temperature for relationship extraction
            self._set_llm_temperature(self.relationship_temperature)
            
            entity_names = [node['name'] for node in nodes]
            entities_str = ', '.join(entity_names)
            
            self._verbose_print(f"Extracting relationships for {len(entity_names)} entities: {entity_names}")
            self._verbose_print(f"Input text for relationship extraction: '{text[:200]}...'")
            
            result = self.relationship_chain.invoke({
                "text": text, 
                "entities": entities_str
            })
            
            self._verbose_print(f"Full relationship extraction LLM output:")
            self._verbose_print("-" * 50)
            self._verbose_print(result)
            self._verbose_print("-" * 50)
            
            relationships = self._parse_relationship_result(result, entity_names)
            
            self._verbose_print(f"Final extracted relationships: {len(relationships)}")
            for rel in relationships:
                self._verbose_print(f"  - {rel['source']} --[{rel['relation']}]--> {rel['target']}")
            
            return relationships
            
        except Exception as e:
            error_msg = f"Error in relationship extraction: {e}"
            self._verbose_print(error_msg, "ERROR")
            print(error_msg)
            return []

    def _parse_relationship_result(self, result: str, valid_entities: List[str]) -> List[Dict]:
        """Parse the LLM output for relationships using the RELATIONSHIP: entity1 | relation | entity2 format.

        Args:
            result (str): The raw LLM output containing relationship information.
            valid_entities (List[str]): List of valid entity names to match against.

        Returns:
            List[Dict]: A list of dictionaries, each containing 'source', 'relation', and 'target' keys.
        """
        relationships = []
        
        try:
            self._verbose_print(f"Raw relationship extraction result: '{result[:200]}...'")
            
            lines = result.strip().split('\n')
            self._verbose_print(f"Found {len(lines)} lines to process")
            
            # Create entity lookup for case-insensitive matching
            entity_lookup = {}
            for entity in valid_entities:
                entity_lookup[entity.lower()] = entity
            
            self._verbose_print(f"Valid entities for matching: {valid_entities}")
            
            for i, line in enumerate(lines):
                line = line.strip()
                if not line:
                    self._verbose_print(f"Line {i+1}: Empty, skipping")
                    continue
                
                if line.upper().startswith('RELATIONSHIP:'):
                    self._verbose_print(f"Line {i+1}: Processing RELATIONSHIP line: '{line}'")
                    
                    relationship_part = line[13:].strip()  # Remove "RELATIONSHIP:" (13 characters)
                    
                    if '|' in relationship_part:
                        parts = [part.strip() for part in relationship_part.split('|')]
                        
                        if len(parts) >= 3:
                            source = parts[0].strip()
                            relation = parts[1].strip()
                            target = parts[2].strip()
                            
                            if not source or not relation or not target:
                                self._verbose_print(f"Line {i+1}: Empty components - source: '{source}', relation: '{relation}', target: '{target}', skipping")
                                continue
                            
                            self._verbose_print(f"Line {i+1}: Parsing '{source}' --[{relation}]--> '{target}'")
                            
                            # Strict entity matching - must exist in valid_entities list
                            source_matched = None
                            target_matched = None
                            
                            # Try exact match first
                            for valid_entity in valid_entities:
                                if source.lower() == valid_entity.lower():
                                    source_matched = valid_entity
                                if target.lower() == valid_entity.lower():
                                    target_matched = valid_entity
                            
                            if source_matched and target_matched:
                                # Clean up relation format
                                formatted_relation = relation.strip().lower().replace(' ', '_')
                                
                                relationships.append({
                                    'source': source_matched, 
                                    'relation': formatted_relation, 
                                    'target': target_matched
                                })
                                self._verbose_print(f"✓ Valid relationship {len(relationships)}: '{source_matched}' --[{formatted_relation}]--> '{target_matched}'")
                            else:
                                self._verbose_print(f"✗ Line {i+1}: REJECTED - Invalid entities:")
                                self._verbose_print(f"  Source: '{source}' -> matched: {source_matched}")
                                self._verbose_print(f"  Target: '{target}' -> matched: {target_matched}")
                                self._verbose_print(f"  Valid entities: {valid_entities}")
                        else:
                            self._verbose_print(f"Line {i+1}: Insufficient parts ({len(parts)} parts): '{relationship_part}', skipping")
                    else:
                        self._verbose_print(f"Line {i+1}: No separator '|' found in relationship part: '{relationship_part}', skipping")
                else:
                    self._verbose_print(f"Line {i+1}: Does not start with 'RELATIONSHIP:', skipping: '{line[:50]}'")
                        
        except Exception as e:
            error_msg = f"Error parsing relationship result: {e}"
            self._verbose_print(error_msg, "ERROR")
            print(error_msg)
        
        return relationships

    def extract_graph_data(self, text: str) -> Tuple[List[Dict], List[Dict]]:
        """Extract both nodes and relationships from text in two separate steps.

        Args:
            text (str): The input text to extract graph data from.

        Returns:
            Tuple[List[Dict], List[Dict]]: A tuple containing (nodes, relationships).
                - nodes: List of dictionaries with 'name' and 'type' keys
                - relationships: List of dictionaries with 'source', 'relation', and 'target' keys
        """
        self._verbose_print("Starting combined graph data extraction")
        
        nodes = self.extract_nodes(text)
        
        relationships = self.extract_relationships(text, nodes)
        
        self._verbose_print(f"Graph extraction complete: {len(nodes)} nodes, {len(relationships)} relationships")
        return nodes, relationships

    def create_graph_document(self, document: Document, nodes_list: List[Dict], edges_list: List[Dict]) -> GraphDocument:
        """Create a GraphDocument from parsed nodes and edges.

        Args:
            document (Document): The source document.
            nodes_list (List[Dict]): List of node dictionaries with 'name' and 'type' keys.
            edges_list (List[Dict]): List of edge dictionaries with 'source', 'relation', and 'target' keys.

        Returns:
            GraphDocument: A GraphDocument containing the nodes and relationships.
        """
        self._verbose_print("Creating GraphDocument from parsed entities and relationships")
        
        node_map = {}
        duplicate_count = 0
        
        for i, node_data in enumerate(nodes_list):
            node_name = node_data['name']
            node_type = node_data['type']
            
            if node_name not in node_map:
                node_map[node_name] = Node(
                    id=node_name,
                    type=node_type
                )
                self._verbose_print(f"Created node: id='{node_name}', type='{node_type}'")
            else:
                duplicate_count += 1
                self._verbose_print(f"Duplicate node found: '{node_name}', skipping")
        
        if duplicate_count > 0:
            self._verbose_print(f"Removed {duplicate_count} duplicate nodes")
        
        relationships = []
        missing_nodes_created = 0
        
        for i, edge_data in enumerate(edges_list):
            source_name = edge_data['source']
            target_name = edge_data['target']
            
            if source_name not in node_map:
                node_map[source_name] = Node(id=source_name, type='Entity')
                missing_nodes_created += 1
                self._verbose_print(f"Created missing source node: id='{source_name}', type='Entity'")
            if target_name not in node_map:
                node_map[target_name] = Node(id=target_name, type='Entity')
                missing_nodes_created += 1
                self._verbose_print(f"Created missing target node: id='{target_name}', type='Entity'")
            
            relationship = Relationship(
                source=node_map[source_name],
                target=node_map[target_name],
                type=edge_data['relation']
            )
            relationships.append(relationship)
            self._verbose_print(f"Created relationship: '{source_name}' --[{edge_data['relation']}]--> '{target_name}'")
        
        if missing_nodes_created > 0:
            self._verbose_print(f"Created {missing_nodes_created} missing nodes from relationships")
        
        graph_doc = GraphDocument(
            nodes=list(node_map.values()),
            relationships=relationships,
            source=document
        )
        
        self._verbose_print(f"GraphDocument created with {len(graph_doc.nodes)} nodes and {len(graph_doc.relationships)} relationships")
        
        if self.verbose:
            self._verbose_print("Final nodes in GraphDocument:")
            for node in graph_doc.nodes:
                self._verbose_print(f"  Node: id='{node.id}', type='{node.type}'")
        
        return graph_doc

    def convert_to_graph_documents(self, documents: List[Document]) -> List[GraphDocument]:
        """Convert a list of documents to graph documents.

        Args:
            documents (List[Document]): List of Document objects to convert.

        Returns:
            List[GraphDocument]: List of GraphDocument objects containing extracted nodes and relationships.
        """
        self._verbose_print(f"Starting conversion of {len(documents)} documents to graph documents")
        
        graph_documents = []
        total_nodes = 0
        total_relationships = 0
        empty_docs = 0
        failed_docs = 0
        
        for i, doc in enumerate(documents):
            doc_start_time = time.time()
            time.sleep(1)
            
            print(f"Processing document {i+1}/{len(documents)}...")
            self._verbose_print(f"Processing document {i+1}: {len(doc.page_content)} characters")
            
            try:
                if not doc.page_content or not doc.page_content.strip():
                    print(f"Document {i+1} is empty, skipping...")
                    self._verbose_print(f"Document {i+1} is empty")
                    graph_documents.append(GraphDocument(nodes=[], relationships=[], source=doc))
                    empty_docs += 1
                    continue
                
                processed_content = self.preprocess_text(doc.page_content)
                
                nodes_list, edges_list = self.extract_graph_data(processed_content)
                
                print(f"Extracted {len(nodes_list)} entities and {len(edges_list)} relationships")
                
                graph_doc = self.create_graph_document(doc, nodes_list, edges_list)
                graph_documents.append(graph_doc)
                
                total_nodes += len(graph_doc.nodes)
                total_relationships += len(graph_doc.relationships)
                
                doc_time = time.time() - doc_start_time
                self._verbose_print(f"Document {i+1} processed in {doc_time:.2f} seconds")
                
            except Exception as e:
                error_msg = f"Error processing document {i+1}: {e}"
                print(error_msg)
                self._verbose_print(error_msg, "ERROR")
                
                graph_documents.append(GraphDocument(nodes=[], relationships=[], source=doc))
                failed_docs += 1
        
        print("Conversion complete.")
        self._verbose_print("="*50)
        self._verbose_print("CONVERSION SUMMARY:")
        self._verbose_print(f"Total documents processed: {len(documents)}")
        self._verbose_print(f"Successful conversions: {len(documents) - empty_docs - failed_docs}")
        self._verbose_print(f"Empty documents: {empty_docs}")
        self._verbose_print(f"Failed documents: {failed_docs}")
        self._verbose_print(f"Total nodes extracted: {total_nodes}")
        self._verbose_print(f"Total relationships extracted: {total_relationships}")
        self._verbose_print(f"Average nodes per document: {total_nodes / max(1, len(documents) - empty_docs - failed_docs):.2f}")
        self._verbose_print(f"Average relationships per document: {total_relationships / max(1, len(documents) - empty_docs - failed_docs):.2f}")
        self._verbose_print("="*50)
        
        return graph_documents
    

    def convert_to_graph_documents_chunked(self, documents: List[Document]) -> List[GraphDocument]:
        """Convert documents with proper chunk processing for long texts.
        
        This version processes chunks separately then merges results.
        """
        self._verbose_print(f"Starting conversion of {len(documents)} documents")
        
        graph_documents = []
        
        for i, doc in enumerate(documents):
            print(f"Processing document {i+1}/{len(documents)}...")
            
            try:
                if not doc.page_content or not doc.page_content.strip():
                    print(f"Document {i+1} is empty, skipping...")
                    graph_documents.append(GraphDocument(nodes=[], relationships=[], source=doc))
                    continue
                
                # Preprocess and get chunks
                processed_content = self.preprocess_text(doc.page_content)
                
                # Split by chunk markers
                if '[CHUNK_BREAK]' in processed_content:
                    chunks = processed_content.split('[CHUNK_BREAK]')
                    chunks = [c.strip() for c in chunks if c.strip()]
                    print(f"  Split into {len(chunks)} chunks")
                else:
                    chunks = [processed_content]
                
                # Process each chunk separately
                all_nodes = []
                all_edges = []
                
                for chunk_idx, chunk in enumerate(chunks):
                    self._verbose_print(f"Processing chunk {chunk_idx+1}/{len(chunks)}")
                    
                    # Extract from this chunk
                    nodes_list, edges_list = self.extract_graph_data(chunk)
                    
                    all_nodes.extend(nodes_list)
                    all_edges.extend(edges_list)
                    
                    print(f"  Chunk {chunk_idx+1}: {len(nodes_list)} entities, {len(edges_list)} relationships")
                    
                    # Small delay between chunks to avoid rate limits
                    if chunk_idx < len(chunks) - 1:
                        time.sleep(0.5)
                
                # Deduplicate nodes (keep first occurrence)
                seen_nodes = {}
                unique_nodes = []
                for node in all_nodes:
                    node_key = node['name'].lower()
                    if node_key not in seen_nodes:
                        seen_nodes[node_key] = node['name']  # Store original case
                        unique_nodes.append(node)
                
                # Deduplicate edges
                seen_edges = set()
                unique_edges = []
                for edge in all_edges:
                    edge_key = (edge['source'].lower(), edge['relation'], edge['target'].lower())
                    if edge_key not in seen_edges:
                        seen_edges.add(edge_key)
                        unique_edges.append(edge)
                
                print(f"After deduplication: {len(unique_nodes)} entities, {len(unique_edges)} relationships")
                
                # Create graph document
                graph_doc = self.create_graph_document(doc, unique_nodes, unique_edges)
                graph_documents.append(graph_doc)
                
                time.sleep(1)  # Delay between documents
                
            except Exception as e:
                error_msg = f"Error processing document {i+1}: {e}"
                print(error_msg)
                self._verbose_print(error_msg, "ERROR")
                graph_documents.append(GraphDocument(nodes=[], relationships=[], source=doc))
        
        return graph_documents